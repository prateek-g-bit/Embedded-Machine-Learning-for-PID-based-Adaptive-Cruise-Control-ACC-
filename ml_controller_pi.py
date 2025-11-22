from gpiozero import Motor, PWMOutputDevice, DistanceSensor, Button
from time import sleep
import math
import pickle
import numpy as np
import tflite_runtime.interpreter as tflite

# === Load your trained ML model and scaler ===
TFLITE_PATH = "tiny_model_quant.tflite"
SCALER_PATH = "scaler.pkl"

# Load model
interpreter = tflite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load scaler
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

def predict_pwm(features):
    X = np.array(features).reshape(1, -1).astype(np.float32)
    X_scaled = scaler.transform(X)
    interpreter.set_tensor(input_details[0]['index'], X_scaled)
    interpreter.invoke()
    pwm_pred = interpreter.get_tensor(output_details[0]['index'])[0][0]
    return int(np.clip(pwm_pred, 0, 255))


# === GPIO and Constants ===
ENA = 17
IN1 = 27
IN2 = 22
IN3 = 23
IN4 = 24
ENB = 25
TRIG = 13
ECHO = 6
ENCODER_DT = 5
COUNTS_PER_REV = 400
WHEEL_DIAMETER = 6.5  # cm
WHEEL_CIRCUM = math.pi * WHEEL_DIAMETER
SAMPLE_INTERVAL = 0.08  # seconds

# PID and control
Kp = 4.5
Ki = 1.5
Kd = 0.2
alpha = 0.97  # EWMA weighting for velocity filtering
distance_filter_alpha = 0.25  # For distance EWMA filtering
setVelocity = 25  # cm/s initial
headwayTime = 1.0
standstillDistance = 15
pwmStepLimit = 20
minPWM = 30
deadbandError = 1
maxTargetVelocityDecrease = 1.5
maxIntegral = 100
MAX_ACCEL = 10  # cm/s^2 — maximum acceleration for target velocity calculation

# State Variables
pulse_count = 0
measuredVelocity = 0
filteredDistance = None
prevError = 0
integral = 0
lastPwmOutput = 0
lastTargetVelocity = setVelocity

def encoder_callback():
    global pulse_count
    pulse_count += 1

encoder = Button(ENCODER_DT, pull_up=True)
encoder.when_pressed = encoder_callback
distance_sensor = DistanceSensor(echo=ECHO, trigger=TRIG, max_distance=4, threshold_distance=0.3)
motor_left = Motor(forward=IN1, backward=IN2, pwm=True)
motor_right = Motor(backward=IN3, forward=IN4, pwm=True)
pwm_ena = PWMOutputDevice(ENA)
pwm_enb = PWMOutputDevice(ENB)

def ewma_filter(prev, new_sample, alpha):
    return alpha * prev + (1 - alpha) * new_sample

# === Main Loop ===
def main():
    global pulse_count, measuredVelocity, prevError, integral, \
        lastPwmOutput, lastTargetVelocity, filteredDistance, setVelocity

    try:
        while True:
            # --- Ultrasonic Distance Reading (EWMA) ---
            rawDistance = int(round(distance_sensor.distance * 100))  # meters → cm
            if filteredDistance is None:
                filteredDistance = rawDistance
            else:
                filteredDistance = int(round(
                    ewma_filter(filteredDistance, rawDistance, distance_filter_alpha)
                ))

            # --- Encoder to Velocity (EWMA applied) ---
            count = pulse_count
            pulse_count = 0
            revs = count / float(COUNTS_PER_REV or 1)
            dist = revs * WHEEL_CIRCUM  # cm
            rawSpeed = dist / SAMPLE_INTERVAL
            measuredVelocity = int(round(
                ewma_filter(measuredVelocity, rawSpeed, alpha)
            ))

            safeDistance = int(round(standstillDistance + headwayTime * measuredVelocity))
            distanceError = int(round(rawDistance - safeDistance))

            v_sq = measuredVelocity ** 2 + 2 * MAX_ACCEL * distanceError
            if v_sq <= 0:
                targetVelocity = 0
            else:
                targetVelocity = int(round(math.sqrt(v_sq)))
            targetVelocity = min(targetVelocity, setVelocity)

            if filteredDistance <= standstillDistance:
                targetVelocity = 0
                integral = 0

            if targetVelocity < lastTargetVelocity:
                diff = lastTargetVelocity - targetVelocity
                if diff > maxTargetVelocityDecrease:
                    targetVelocity = lastTargetVelocity - int(round(maxTargetVelocityDecrease))
            lastTargetVelocity = targetVelocity

            # velocityError = targetVelocity - measuredVelocity
            # pwmOutput = lastPwmOutput
            # pidOutput = 0
            # if abs(velocityError) < deadbandError:
            #     pwmOutput = lastPwmOutput
            #     pidOutput = 0
            # else:
            #     integral += velocityError * SAMPLE_INTERVAL
            #     integral = max(-maxIntegral, min(integral, maxIntegral))
            #     derivative = (velocityError - prevError) / SAMPLE_INTERVAL
            #     prevError = velocityError
            #     pidOutput = Kp * velocityError + Ki * integral + Kd * derivative
            #     pwmOutput = int(min(max(pidOutput, 0), 255))
            #     if 0 < pwmOutput < minPWM:
            #         pwmOutput = minPWM
            # --- ML-based PWM prediction ---
            features = [
                filteredDistance, safeDistance, distanceError,
                targetVelocity, measuredVelocity, velocityError
            ]
            pwmOutput = predict_pwm(features)

            

            if pwmOutput > lastPwmOutput + pwmStepLimit:
                pwmOutput = lastPwmOutput + pwmStepLimit
            elif pwmOutput < lastPwmOutput - pwmStepLimit:
                pwmOutput = lastPwmOutput - pwmStepLimit
            lastPwmOutput = pwmOutput

            pwm_val = max(0.0, min(pwmOutput / 255.0, 1.0))
            pwm_ena.value = pwm_val
            pwm_enb.value = pwm_val
            if pwm_val > 0:
                motor_left.forward()
                motor_right.forward()
            else:
                motor_left.stop()
                motor_right.stop()

            # Print key values for local monitoring
            data_str = (
                f"{filteredDistance},{safeDistance},{distanceError},"
                f"{targetVelocity},{measuredVelocity},{velocityError},"
                f"{int(round(2 * MAX_ACCEL * distanceError))},{int(round(pidOutput))},{pwmOutput}"
            )
            print(data_str)

            sleep(SAMPLE_INTERVAL)

    except KeyboardInterrupt:
        print("Program stopped by user.")
    finally:
        pwm_ena.off()
        pwm_enb.off()
        motor_left.stop()
        motor_right.stop()
        print("All systems safely shut down.")

if __name__ == "__main__":
    main()
