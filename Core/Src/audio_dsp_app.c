/* ============================================================
 * audio_dsp_app.c
 *
 * STM32 Nucleo-F446RE real-time voice DSP (FreeRTOS)
 *
 *   Mic  (INMP441)   -> I2S2 RX DMA (circular, ping-pong)
 *   Amp  (MAX98357A) -> I2S3 TX DMA (circular, ping-pong)
 *   Pot              -> ADC1_IN0 (PA0)
 *   Mode btn         -> PC13 (onboard blue B1)
 *   Kill btn         -> PC1
 *   Heartbeat LED    -> PA5 (LD2)
 *
 * Modes: PASS_THROUGH, ECHO, PITCH_SHIFT
 *
 * IMPORTANT - I2S buffers are STEREO (interleaved L,R,L,R...).
 * The INMP441 (L/R pin = GND) only drives the LEFT slot, so we read
 * only even indices, and write the processed mono sample into BOTH
 * slots of the TX buffer (the amp mixes (L+R)/2, so duplicating
 * keeps full volume).
 *
 * Assumes I2S sample rate = 16 kHz (filter constants below).
 *
 * Call StartAudioApp() from main() after MX_*_Init() and before
 * the scheduler starts.
 * ============================================================ */

#include "main.h"
#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"
#include "semphr.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

extern I2S_HandleTypeDef hi2s2;   /* mic  RX */
extern I2S_HandleTypeDef hi2s3;   /* amp  TX */
extern ADC_HandleTypeDef hadc1;   /* pot     */

/* ---------------- Pin definitions ---------------- */
#define MODE_BTN_PORT   GPIOC
#define MODE_BTN_PIN    GPIO_PIN_13   /* onboard blue B1 USER button */
#define KILL_BTN_PORT   GPIOC
#define KILL_BTN_PIN    GPIO_PIN_1
#define LED_PORT        GPIOA
#define LED_PIN         GPIO_PIN_5

/* ---------------- Modes ---------------- */
#define MODE_PASS_THROUGH  0
#define MODE_ECHO          1
#define MODE_PITCH_SHIFT   2
#define NUM_MODES          3

static const char *modeNames[NUM_MODES] = { "PASS_THROUGH", "ECHO", "PITCH_SHIFT" };

/* =========================================================
 * TUNING KNOBS (adjust by ear / using the serial debug line)
 * ========================================================= */
#define OUTPUT_GAIN      30.0f   /* main volume. Lower = quieter, higher = louder  */

/* Crackle diagnostic (leave 0 for normal operation):
 *   0 = normal mic -> speaker
 *   1 = output pure digital silence (ignores the mic completely)
 *   2 = output a clean 440 Hz tone  (ignores the mic completely)  */
#define AUDIO_TEST_MODE  0
#define GATE_THRESHOLD   10.0f   /* mute below this input level (16-bit counts).
                                    Read "InPeak" in silence, set ~1.5x that.     */
#define GATE_FLOOR       0.05f   /* gain applied while gated (0 = full mute)      */
#define GATE_HOLD_SAMPLES 1600   /* keep gate open this long after speech (~100 ms) */
#define DC_BLOCK_R       0.97f   /* DC/rumble high-pass (~75 Hz at 16 kHz)        */
#define SPIKE_FILTER     1       /* 1 = 3-point median removes single-sample pops */

/* Output low-pass: 2nd-order Butterworth, fc = 4 kHz @ 16 kHz sample rate.
   Steeper than the old one-pole filter, so it cuts hiss without dulling speech.
   (If your sample rate is not 16 kHz, these constants must be recomputed.) */
#define LP_B0   0.29289f
#define LP_B1   0.58579f
#define LP_B2   0.29289f
#define LP_A1   0.0f
#define LP_A2   0.17157f

/* ---------------- Audio / DMA configuration ---------------- */
#define AUDIO_FRAME_SIZE   128                              /* MONO samples per block  */
#define AUDIO_CHANNELS     2                                /* I2S is stereo           */
#define AUDIO_HALF_LEN     (AUDIO_FRAME_SIZE * AUDIO_CHANNELS) /* half-words per half  */
#define AUDIO_BUF_LEN      (AUDIO_HALF_LEN * 2)             /* ping + pong             */

static int16_t i2sRxBuf[AUDIO_BUF_LEN];   /* filled by mic DMA  */
static int16_t i2sTxBuf[AUDIO_BUF_LEN];   /* drained by amp DMA */

/* ---------------- Message queue structure ---------------- */
typedef struct {
    uint8_t  mode;
    uint16_t parameter;
} DSPConfig_t;

/* ---------------- DSP buffers ---------------- */
#define DELAY_BUFFER_SIZE  4000
static int16_t  delayBuffer[DELAY_BUFFER_SIZE] = {0};
static uint16_t delayWriteIdx = 0;

#define PITCH_BUFFER_SIZE  2048
static int16_t  pitchBuffer[PITCH_BUFFER_SIZE] = {0};
static uint16_t pitchWriteIdx = 0;
static float    pitchReadIdx = 0.0f;

/* ---------------- FreeRTOS handles ---------------- */
static TaskHandle_t Task1_Handle = NULL;   /* DSP        */
static TaskHandle_t Task2_Handle = NULL;   /* Control    */
static TaskHandle_t Task3_Handle = NULL;   /* Heartbeat  */

static QueueHandle_t     dspConfigQueue;
static SemaphoreHandle_t dspProcessSemaphore;

/* which half of the buffer is ready to be processed */
static volatile uint8_t rxHalfReady = 0;   /* 0 = first half, 1 = second half */

/* diagnostics shared between DSP task (writer) and control task (printer) */
static volatile uint8_t  dspBusy = 0;
static volatile uint32_t overrunCount = 0;   /* DMA finished a block before DSP finished the last */
static volatile int16_t  dbgInPeak = 0;
static volatile int16_t  dbgOutPeak = 0;
static volatile uint8_t  dbgMode = 0;
static volatile uint16_t dbgParam = 0;

/* =========================================================
 * I2S DMA callbacks == the "DMA ISR"
 * ========================================================= */
void HAL_I2S_RxHalfCpltCallback(I2S_HandleTypeDef *hi2s)
{
    if (hi2s->Instance == hi2s2.Instance) {
        BaseType_t xHigherPriorityTaskWoken = pdFALSE;
        if (dspBusy) overrunCount++;
        rxHalfReady = 0; /* first half just filled */
        xSemaphoreGiveFromISR(dspProcessSemaphore, &xHigherPriorityTaskWoken);
        portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
    }
}

void HAL_I2S_RxCpltCallback(I2S_HandleTypeDef *hi2s)
{
    if (hi2s->Instance == hi2s2.Instance) {
        BaseType_t xHigherPriorityTaskWoken = pdFALSE;
        if (dspBusy) overrunCount++;
        rxHalfReady = 1; /* second half just filled */
        xSemaphoreGiveFromISR(dspProcessSemaphore, &xHigherPriorityTaskWoken);
        portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
    }
}

/* =========================================================
 * Emergency shutdown
 * ========================================================= */
static void shutdownSystem(void)
{
    printf("\r\n*** SHUTDOWN INITIATED ***\r\n");
    printf("Terminating all tasks and DMA...\r\n");

    HAL_I2S_DMAStop(&hi2s2);
    HAL_I2S_DMAStop(&hi2s3);
    HAL_GPIO_WritePin(LED_PORT, LED_PIN, GPIO_PIN_RESET);

    if (Task1_Handle != NULL) vTaskDelete(Task1_Handle);
    if (Task3_Handle != NULL) vTaskDelete(Task3_Handle);

    printf("System Halted.\r\n");
    Task2_Handle = NULL;
    vTaskDelete(NULL); /* delete self (Task2) */
}

/* =========================================================
 * Two-tap crossfaded read from pitchBuffer (smooth pitch shift).
 * Reads two positions half a buffer apart, each weighted by a
 * triangular window that fades to zero where that tap would glitch.
 * ========================================================= */
static int16_t pitchShiftRead(float readPos)
{
    const float grainSize = (float)(PITCH_BUFFER_SIZE / 2);

    float pos1 = readPos;
    float pos2 = readPos + grainSize;
    if (pos2 >= PITCH_BUFFER_SIZE) pos2 -= PITCH_BUFFER_SIZE;

    float phase   = fmodf(readPos, grainSize) / grainSize;
    float window1 = 1.0f - fabsf(phase - 0.5f) * 2.0f;

    float phase2 = phase + 0.5f;
    if (phase2 >= 1.0f) phase2 -= 1.0f;
    float window2 = 1.0f - fabsf(phase2 - 0.5f) * 2.0f;

    int16_t s1 = pitchBuffer[(int)pos1];
    int16_t s2 = pitchBuffer[(int)pos2];

    float mixed = (float)s1 * window1 + (float)s2 * window2;
    if (mixed > 32767.0f)  mixed = 32767.0f;
    if (mixed < -32768.0f) mixed = -32768.0f;
    return (int16_t)mixed;
}

/* =========================================================
 * TASK 1: DSP Task (highest priority)
 *
 * Per-sample chain:
 *   left-channel pick -> DC block -> noise gate -> mode effect
 *   -> gain + tanh soft saturation -> low-pass -> write to L and R
 * ========================================================= */
static void Task1_DSP(void *pvParameters)
{
    (void)pvParameters;
    DSPConfig_t currentConfig = { MODE_PASS_THROUGH, 0 };
    DSPConfig_t incomingConfig;

    /* filter / gate state (persists because this loop never exits) */
    float dcPrevIn = 0.0f, dcPrevOut = 0.0f;
    float gateEnv = 0.0f, gateGain = 0.0f;
    int32_t gateHold = 0;
    float med1 = 0.0f, med2 = 0.0f;                 /* previous two samples (median filter) */
    float lpX1 = 0.0f, lpX2 = 0.0f, lpY1 = 0.0f, lpY2 = 0.0f; /* biquad state */

    for (;;) {
        if (xSemaphoreTake(dspProcessSemaphore, portMAX_DELAY) == pdTRUE) {
            dspBusy = 1;

            if (xQueueReceive(dspConfigQueue, &incomingConfig, 0) == pdTRUE) {
                currentConfig = incomingConfig;
            }

            uint16_t base = rxHalfReady ? AUDIO_HALF_LEN : 0;
            int16_t *readBuffer  = &i2sRxBuf[base];
            int16_t *writeBuffer = &i2sTxBuf[base];

            /* per-block parameters */
            uint16_t delayLength = 0;
            float pitchMultiplier = 1.0f;

            if (currentConfig.mode == MODE_ECHO) {
                delayLength = 100 + ((uint32_t)currentConfig.parameter * (DELAY_BUFFER_SIZE - 101)) / 4095;
            } else if (currentConfig.mode == MODE_PITCH_SHIFT) {
                pitchMultiplier = 0.5f + ((float)currentConfig.parameter / 4095.0f) * 1.5f;
            }

            float inPeak = 0.0f, outPeak = 0.0f;

            for (int i = 0; i < AUDIO_FRAME_SIZE; i++) {

                /* 1. pick LEFT channel (even index) - INMP441 L/R pin = GND */
                float x = (float)readBuffer[2 * i];

                /* 2. DC-blocking high-pass */
                float dc = x - dcPrevIn + DC_BLOCK_R * dcPrevOut;
                dcPrevIn  = x;
                dcPrevOut = dc;
                if (dc > 32767.0f)  dc = 32767.0f;
                if (dc < -32768.0f) dc = -32768.0f;

#if SPIKE_FILTER
                /* 2b. 3-point median: removes single-sample pops (e.g. a bad
                       bit from a wobbly wire) without touching normal speech. */
                {
                    float a = med2, b = med1, c = dc;
                    float lo = fminf(a, fminf(b, c));
                    float hi = fmaxf(a, fmaxf(b, c));
                    float mid = a + b + c - lo - hi;
                    med2 = med1;
                    med1 = dc;
                    dc = mid;
                }
#endif

                float absDc = fabsf(dc);
                if (absDc > inPeak) inPeak = absDc;

                /* 3. noise gate: fast attack, held open after speech, smoothed
                      gain so it never clicks. Keeps idle hiss out of the effects. */
                gateEnv = (absDc > gateEnv) ? absDc : gateEnv * 0.999f;
                if (gateEnv > GATE_THRESHOLD) {
                    gateHold = GATE_HOLD_SAMPLES;
                } else if (gateHold > 0) {
                    gateHold--;
                }
                float gateTarget = (gateHold > 0) ? 1.0f : GATE_FLOOR;
                float gateCoeff  = (gateTarget > gateGain) ? 0.05f : 0.002f;
                gateGain += (gateTarget - gateGain) * gateCoeff;

                int16_t rawSample = (int16_t)(dc * gateGain);
                int16_t processedSample = rawSample;

                /* 4. mode effect */
                switch (currentConfig.mode) {
                    case MODE_PASS_THROUGH:
                        processedSample = rawSample;
                        break;

                    case MODE_ECHO: {
                        int16_t delayReadIdx = (int16_t)delayWriteIdx - (int16_t)delayLength;
                        if (delayReadIdx < 0) delayReadIdx += DELAY_BUFFER_SIZE;

                        int16_t delayedSample = delayBuffer[delayReadIdx];
                        processedSample = (rawSample / 2) + (delayedSample / 2);

                        delayBuffer[delayWriteIdx] = processedSample;
                        delayWriteIdx = (delayWriteIdx + 1) % DELAY_BUFFER_SIZE;
                        break;
                    }

                    case MODE_PITCH_SHIFT: {
                        pitchBuffer[pitchWriteIdx] = rawSample;
                        processedSample = pitchShiftRead(pitchReadIdx);
                        pitchReadIdx += pitchMultiplier;
                        if (pitchReadIdx >= PITCH_BUFFER_SIZE) pitchReadIdx -= PITCH_BUFFER_SIZE;
                        pitchWriteIdx = (pitchWriteIdx + 1) % PITCH_BUFFER_SIZE;
                        break;
                    }
                }

                /* 5. gain + tanh soft saturation (loud but never harshly clipped) */
                float driven    = (float)processedSample * OUTPUT_GAIN;
                float saturated = tanhf(driven / 32767.0f) * 32767.0f;

                /* 6. 2nd-order low-pass (4 kHz) to soften residual hiss */
                float lpY = LP_B0 * saturated + LP_B1 * lpX1 + LP_B2 * lpX2
                          - LP_A1 * lpY1 - LP_A2 * lpY2;
                lpX2 = lpX1;  lpX1 = saturated;
                lpY2 = lpY1;  lpY1 = lpY;
                if (lpY > 32767.0f)  lpY = 32767.0f;
                if (lpY < -32768.0f) lpY = -32768.0f;
                int16_t out = (int16_t)lpY;

#if AUDIO_TEST_MODE == 1
                out = 0;                                   /* digital silence */
#elif AUDIO_TEST_MODE == 2
                {
                    static float tonePhase = 0.0f;         /* clean 440 Hz @ 16 kHz */
                    tonePhase += 440.0f * 6.2831853f / 16000.0f;
                    if (tonePhase > 6.2831853f) tonePhase -= 6.2831853f;
                    out = (int16_t)(sinf(tonePhase) * 3000.0f);
                }
#endif

                /* 7. mono -> both I2S slots (amp mixes L+R /2) */
                writeBuffer[2 * i]     = out;
                writeBuffer[2 * i + 1] = out;

                float absOut = fabsf((float)out);
                if (absOut > outPeak) outPeak = absOut;
            }

            dbgInPeak  = (int16_t)inPeak;
            dbgOutPeak = (int16_t)outPeak;
            dbgMode    = currentConfig.mode;
            dbgParam   = currentConfig.parameter;

            dspBusy = 0;
        }
    }
}

/* =========================================================
 * TASK 2: Mode switching, pot reading, debug printing
 * ========================================================= */
static void Task2_Control(void *pvParameters)
{
    (void)pvParameters;

    /* Start audio DMA only now that the scheduler is running, so the
       DMA callbacks can safely use FreeRTOS FromISR calls. */
    HAL_I2S_Transmit_DMA(&hi2s3, (uint16_t *)i2sTxBuf, AUDIO_BUF_LEN);
    HAL_I2S_Receive_DMA(&hi2s2, (uint16_t *)i2sRxBuf, AUDIO_BUF_LEN);

    uint8_t currentMode = MODE_PASS_THROUGH;
    GPIO_PinState lastBtnState   = GPIO_PIN_SET;  /* pull-up idle = HIGH */
    GPIO_PinState stableState    = GPIO_PIN_SET;
    TickType_t lastDebounceTime  = 0;
    const TickType_t debounceDelay = pdMS_TO_TICKS(40);
    uint8_t printDiv = 0;

    DSPConfig_t configToSend;

    for (;;) {
        if (HAL_GPIO_ReadPin(KILL_BTN_PORT, KILL_BTN_PIN) == GPIO_PIN_RESET) {
            shutdownSystem();
        }

        /* ---- software-debounced mode button ---- */
        GPIO_PinState btnState = HAL_GPIO_ReadPin(MODE_BTN_PORT, MODE_BTN_PIN);
        TickType_t now = xTaskGetTickCount();

        if (btnState != lastBtnState) {
            lastDebounceTime = now;
        }

        if ((now - lastDebounceTime) > debounceDelay) {
            if (btnState != stableState) {
                stableState = btnState;
                if (stableState == GPIO_PIN_RESET) { /* press */
                    currentMode = (currentMode + 1) % NUM_MODES;
                    printf("\r\n>>> BUTTON PRESSED: Mode changed to %s\r\n\r\n",
                           modeNames[currentMode]);
                }
            }
        }
        lastBtnState = btnState;

        /* ---- pot ---- */
        HAL_ADC_Start(&hadc1);
        HAL_ADC_PollForConversion(&hadc1, 5);
        uint16_t potValue = (uint16_t)HAL_ADC_GetValue(&hadc1);

        configToSend.mode = currentMode;
        configToSend.parameter = (currentMode == MODE_ECHO || currentMode == MODE_PITCH_SHIFT)
                                  ? potValue : 0;
        xQueueOverwrite(dspConfigQueue, &configToSend);

        /* ---- debug line every ~500 ms (printed here, NOT in the DSP task,
                so slow UART output can never make the audio miss a deadline) ---- */
        if (++printDiv >= 25) {
            printDiv = 0;
            printf("[AUDIO] Mode: %s | Pot: %u | InPeak: %d | OutPeak: %d | Overruns: %lu\r\n",
                   modeNames[dbgMode], dbgParam, dbgInPeak, dbgOutPeak,
                   (unsigned long)overrunCount);
        }

        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

/* =========================================================
 * TASK 3: Heartbeat
 * ========================================================= */
static void Task3_Heartbeat(void *pvParameters)
{
    (void)pvParameters;
    for (;;) {
        HAL_GPIO_TogglePin(LED_PORT, LED_PIN);
        vTaskDelay(pdMS_TO_TICKS(500));
    }
}

/* =========================================================
 * Public entry point - call from main() before scheduler start
 * ========================================================= */
void StartAudioApp(void)
{
    printf("System Initialized. Starting DSP Engine...\r\n");

    dspConfigQueue      = xQueueCreate(1, sizeof(DSPConfig_t));
    dspProcessSemaphore = xSemaphoreCreateBinary();

    xTaskCreate(Task1_DSP,       "DSP_Task",  1024, NULL, 4, &Task1_Handle);
    xTaskCreate(Task2_Control,   "Ctrl_Task",  768, NULL, 2, &Task2_Handle);
    xTaskCreate(Task3_Heartbeat, "HB_Task",    256, NULL, 1, &Task3_Handle);
}
