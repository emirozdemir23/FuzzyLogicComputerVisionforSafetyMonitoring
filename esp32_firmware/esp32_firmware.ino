#include <Wire.h>
#include "rgb_lcd.h"
#include <DHT.h>
#include <ChainableLED.h>

#define DHTPIN 4
#define DHTTYPE DHT11
#define GAS_PIN 34
#define BUZZER_PIN 27
#define RGB_CLK_PIN 25
#define RGB_DATA_PIN 26
#define NUM_LEDS 1

DHT dht(DHTPIN, DHTTYPE);
rgb_lcd lcd;
ChainableLED leds(RGB_CLK_PIN, RGB_DATA_PIN, NUM_LEDS);

int buzzerState = 0; 
int ledR = 0, ledG = 255, ledB = 0; 

unsigned long lastSensorRead = 0;
const unsigned long sensorInterval = 2000; // DHT11 için en güvenli 2 saniyelik aralık
unsigned long lastBuzzerToggle = 0;
bool buzzerToggleState = false;
const unsigned long intermittentInterval = 200; 

void setup() {
  Serial.begin(115200);
  dht.begin();
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  
  lcd.begin(16, 2);
  lcd.setRGB(0, 255, 0); 
  lcd.print("SANTIYE GUVENLIK");
  lcd.setCursor(0, 1);
  lcd.print("SISTEM AKTIF...");
  
  leds.setColorRGB(0, ledR, ledG, ledB);
}

void loop() {
  if (Serial.available() > 0) {
    String inputString = Serial.readStringUntil('\n');
    parsePythonCommands(inputString);
  }
  handleBuzzer();
  unsigned long currentMillis = millis();
  if (currentMillis - lastSensorRead >= sensorInterval) {
    lastSensorRead = currentMillis;
    sendSensorData();
  }
}

void parsePythonCommands(String data) {
  int buzzIndex = data.indexOf("BUZZ:");
  int rgbIndex = data.indexOf(",RGB:");
  if (buzzIndex != -1 && rgbIndex != -1) {
    String buzzStr = data.substring(buzzIndex + 5, rgbIndex);
    buzzerState = buzzStr.toInt();
    String rgbStr = data.substring(rgbIndex + 5);
    int firstUnder = rgbStr.indexOf('_');
    int secondUnder = rgbStr.indexOf('_', firstUnder + 1);
    if (firstUnder != -1 && secondUnder != -1) {
      ledR = rgbStr.substring(0, firstUnder).toInt();
      ledG = rgbStr.substring(firstUnder + 1, secondUnder).toInt();
      ledB = rgbStr.substring(secondUnder + 1).toInt();
      leds.setColorRGB(0, ledR, ledG, ledB);
      lcd.setRGB(ledR, ledG, ledB);
    }
  }
}

void handleBuzzer() {
  unsigned long currentMillis = millis();
  if (buzzerState == 0) {
    digitalWrite(BUZZER_PIN, LOW);
  } 
  else if (buzzerState == 1) {
    if (currentMillis - lastBuzzerToggle >= intermittentInterval) {
      lastBuzzerToggle = currentMillis;
      buzzerToggleState = !buzzerToggleState;
      digitalWrite(BUZZER_PIN, buzzerToggleState ? HIGH : LOW);
    }
  } 
  else if (buzzerState == 2) {
    digitalWrite(BUZZER_PIN, HIGH);
  }
}

void sendSensorData() {
  float h = dht.readHumidity();
  float t = dht.readTemperature();
  int gasRaw = map(analogRead(GAS_PIN), 0, 4095, 0, 2500); // 12-bit ölçeklendirme yaması

  // Python tarafına kesintisiz veri akışı (W3 Düzeltmesi)
  Serial.print("GAS:");
  Serial.print(gasRaw);
  Serial.print(",TEMP:");
  Serial.print(t, 1);
  Serial.print(",HUM:");
  Serial.println(h, 1);

  // Satır 1: G:XXXXppm T:XX°C (Küsuratsız ve milimetrik)
  String line0 = "G:" + String(gasRaw) + "ppm T:";
  if (isnan(t)) {
    line0 += "--";
  } else {
    line0 += String((int)t); 
  }
  line0 += (char)223; // Fiziksel derece sembolü
  line0 += "C";
  while (line0.length() < 16) line0 += ' '; 

  lcd.setCursor(0, 0);
  lcd.print(line0.substring(0, 16));

  // Satır 2: Tam 16 karakterlik pürüzsüz Türkçe uyarılar (O4 Düzeltmesi)
  String line1;
  if (buzzerState == 0)       line1 = "ALAN GUVENLI    ";
  else if (buzzerState == 1)  line1 = "DIKKAT: RISK VAR";
  else                        line1 = "YUKSEK TEHLIKE! ";

  lcd.setCursor(0, 1);
  lcd.print(line1.substring(0, 16));
}