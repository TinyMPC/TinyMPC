// Minimal stand-in for the Arduino core, for QEMU only.
// micros() returns executed instructions (QEMU -icount), NOT microseconds.
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#ifdef __cplusplus
extern "C" {
#endif
unsigned long micros(void);
static inline void delay(int ms) { (void)ms; }
static inline void pinMode(int pin, int mode) { (void)pin; (void)mode; }
#define LED_BUILTIN 13
#define OUTPUT 1
#define PROGMEM
#ifdef __cplusplus
}
struct SerialShim {
    void begin(long) {}
    explicit operator bool() const { return true; }
    void print(const char *s) { fputs(s, stdout); }
    void print(int v) { printf("%d", v); }
    void print(double v, int = 2) { printf("%g", v); }
    void println(const char *s = "") { puts(s); }
    void println(int v) { printf("%d\n", v); }
    void println(double v, int = 2) { printf("%g\n", v); }
};
static SerialShim Serial;
#endif
