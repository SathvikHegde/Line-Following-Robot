#include <Arduino.h>

constexpr uint8_t NUM_SENSORS = 5;
constexpr uint8_t SENSOR_PINS[NUM_SENSORS] = { A0, A1, A2, A3, A4 };

constexpr uint8_t PIN_PWMA = 9;
constexpr uint8_t PIN_AIN1 = 4;
constexpr uint8_t PIN_AIN2 = 5;
constexpr uint8_t PIN_STBY = 6;
constexpr uint8_t PIN_BIN1 = 7;
constexpr uint8_t PIN_BIN2 = 8;
constexpr uint8_t PIN_PWMB = 10;
constexpr uint8_t PIN_LED  = LED_BUILTIN;

constexpr bool BLACK_IS_HIGH = true;

constexpr uint32_t CALIB_DURATION_MS    = 4000UL;
constexpr uint32_t LOOP_PERIOD_US       = 5000UL;
constexpr float    DT_SEC               = LOOP_PERIOD_US * 1e-6f;
constexpr uint32_t LINE_LOST_TIMEOUT_MS = 800UL;

constexpr float SENSOR_WEIGHTS[NUM_SENSORS] = { -2.0f, -1.0f, 0.0f, 1.0f, 2.0f };
constexpr float LINE_DETECT_THRESH          = 0.15f;
constexpr float LINE_LOST_FALLBACK_ERR      = 2.5f;

// Cap PWM at ~84% to protect 6V motors on a 2S 7.4V LiPo
constexpr int BASE_PWM = 140;
constexpr int MAX_PWM  = 215;

constexpr float KP             = 95.0f;
constexpr float KI             = 4.0f;
constexpr float KD             = 7.5f;
constexpr float INTEGRAL_LIMIT = 1.5f;

int rMin[NUM_SENSORS];
int rMax[NUM_SENSORS];

float integralAcc    = 0.0f;
float prevError      = 0.0f;
float lastValidError = 0.0f;
bool  hasPrevError   = false;
bool  wasLineLost    = false;

uint32_t lastLoopUs     = 0;
uint32_t lineLostStart  = 0;
bool     lineLostTiming = false;
bool     safetyHalted   = false;

void driveSingleMotor(uint8_t in1, uint8_t in2, uint8_t pwmPin, int cmd) {
    cmd = constrain(cmd, -MAX_PWM, MAX_PWM);

    if (cmd > 0) {
        digitalWrite(in1, HIGH);
        digitalWrite(in2, LOW);
        analogWrite(pwmPin, cmd);
    } else if (cmd < 0) {
        digitalWrite(in1, LOW);
        digitalWrite(in2, HIGH);
        analogWrite(pwmPin, -cmd);
    } else {
        // Active short-brake
        digitalWrite(in1, HIGH);
        digitalWrite(in2, HIGH);
        analogWrite(pwmPin, 0);
    }
}

void setMotors(int leftCmd, int rightCmd) {
    driveSingleMotor(PIN_AIN1, PIN_AIN2, PIN_PWMA, leftCmd);
    driveSingleMotor(PIN_BIN1, PIN_BIN2, PIN_PWMB, rightCmd);
}

void emergencyStop() {
    setMotors(0, 0);
    digitalWrite(PIN_STBY, LOW);
    safetyHalted = true;
}

void calibrateSensors() {
    for (uint8_t i = 0; i < NUM_SENSORS; i++) {
        rMin[i] = 1023;
        rMax[i] = 0;
    }

    uint32_t startMs     = millis();
    uint32_t lastBlinkMs = startMs;
    bool     ledState    = false;

    while ((uint32_t)(millis() - startMs) < CALIB_DURATION_MS) {
        for (uint8_t i = 0; i < NUM_SENSORS; i++) {
            int raw = analogRead(SENSOR_PINS[i]);
            if (raw < rMin[i]) rMin[i] = raw;
            if (raw > rMax[i]) rMax[i] = raw;
        }

        if ((uint32_t)(millis() - lastBlinkMs) >= 100UL) {
            lastBlinkMs = millis();
            ledState    = !ledState;
            digitalWrite(PIN_LED, ledState);
        }
    }

    for (uint8_t i = 0; i < NUM_SENSORS; i++) {
        if ((rMax[i] - rMin[i]) < 40) {
            rMin[i] = 100;
            rMax[i] = 900;
        }
    }

    digitalWrite(PIN_LED, LOW);
}

bool readLineError(float &errorOut) {
    float weightedSum = 0.0f;
    float totalWeight = 0.0f;

    for (uint8_t i = 0; i < NUM_SENSORS; i++) {
        int   raw  = analogRead(SENSOR_PINS[i]);
        float span = (float)(rMax[i] - rMin[i]);
        float norm = constrain((raw - rMin[i]) / span, 0.0f, 1.0f);

        float w = BLACK_IS_HIGH ? norm : (1.0f - norm);
        if (w < 0.05f) w = 0.0f;

        weightedSum += SENSOR_WEIGHTS[i] * w;
        totalWeight += w;
    }

    if (totalWeight >= LINE_DETECT_THRESH) {
        errorOut = weightedSum / totalWeight;
        return true;
    }
    return false;
}

void setup() {
    pinMode(PIN_PWMA, OUTPUT);
    pinMode(PIN_AIN1, OUTPUT);
    pinMode(PIN_AIN2, OUTPUT);
    pinMode(PIN_STBY, OUTPUT);
    pinMode(PIN_BIN1, OUTPUT);
    pinMode(PIN_BIN2, OUTPUT);
    pinMode(PIN_PWMB, OUTPUT);
    pinMode(PIN_LED,  OUTPUT);

    digitalWrite(PIN_STBY, LOW);
    setMotors(0, 0);

    calibrateSensors();

    digitalWrite(PIN_STBY, HIGH);
    lastLoopUs = micros();
}

void loop() {
    if (safetyHalted) {
        static uint32_t faultBlinkMs = 0;
        if ((uint32_t)(millis() - faultBlinkMs) >= 250UL) {
            faultBlinkMs = millis();
            digitalWrite(PIN_LED, !digitalRead(PIN_LED));
        }
        return;
    }

    uint32_t nowUs = micros();
    if ((uint32_t)(nowUs - lastLoopUs) < LOOP_PERIOD_US) {
        return;
    }
    lastLoopUs += LOOP_PERIOD_US;
    if ((uint32_t)(nowUs - lastLoopUs) > (LOOP_PERIOD_US * 4UL)) {
        lastLoopUs = nowUs;
    }

    float error = 0.0f;
    bool  lineDetected = readLineError(error);

    if (lineDetected) {
        lineLostTiming = false;
        lastValidError = error;

        if (wasLineLost) {
            prevError   = error;
            wasLineLost = false;
        }
    } else {
        if (!lineLostTiming) {
            lineLostTiming = true;
            lineLostStart  = millis();
        }

        if ((uint32_t)(millis() - lineLostStart) >= LINE_LOST_TIMEOUT_MS) {
            emergencyStop();
            return;
        }

        if (lastValidError > 0.0f) {
            error = +LINE_LOST_FALLBACK_ERR;
        } else if (lastValidError < 0.0f) {
            error = -LINE_LOST_FALLBACK_ERR;
        } else {
            error = 0.0f;
        }
        wasLineLost = true;
    }

    float derivative = 0.0f;
    if (hasPrevError) {
        derivative = (error - prevError) / DT_SEC;
    } else {
        hasPrevError = true;
    }
    prevError = error;

    // Only integrate while on the line to avoid windup during recovery pivots
    if (lineDetected) {
        integralAcc = constrain(integralAcc + error * DT_SEC, -INTEGRAL_LIMIT, INTEGRAL_LIMIT);
    }

    float u = (KP * error) + (KI * integralAcc) + (KD * derivative);

    int leftCmd  = (int)roundf(BASE_PWM + u);
    int rightCmd = (int)roundf(BASE_PWM - u);
    setMotors(leftCmd, rightCmd);
}
