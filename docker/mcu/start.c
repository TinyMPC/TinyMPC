/* Start-up code for QEMU's mps2-an500 (Cortex-M7): vectors, FPU, semihosting
 * output, heap, and an instruction counter from SysTick. With "-icount shift=0"
 * one instruction takes 1 ns of virtual time, and SysTick runs at 25 MHz, so the
 * resolution is 40 instructions. */
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

extern uint32_t _stack_top;
extern char _heap_start, _heap_end;
extern void __libc_init_array(void);
extern int main(void);
void Reset_Handler(void);
void *__dso_handle;
void _init(void) {}
void _fini(void) {}
void Fault_Handler(void);
void SysTick_Handler(void);

#define SYST_CSR (*(volatile uint32_t *)0xE000E010)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018)
#define CPACR (*(volatile uint32_t *)0xE000ED88)

__attribute__((section(".vectors"), used)) static void *const vectors[16] = {
    &_stack_top, Reset_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler,
    Fault_Handler, 0, 0, 0, 0, Fault_Handler, Fault_Handler, 0, Fault_Handler, SysTick_Handler};

static int semihost(int op, const void *arg) {
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

int _write(int fd, const char *buf, int len) {
    char out[129];
    (void)fd;
    for (int i = 0; i < len;) {
        int n = 0;
        while (n < 128 && i < len) out[n++] = buf[i++];
        out[n] = 0;
        semihost(0x04, out);
    }
    return len;
}

void _exit(int code) {
    (void)code;
    semihost(0x18, (void *)0x20026);
    for (;;) {
    }
}

static char *brk_now = &_heap_start;
void *_sbrk(ptrdiff_t inc) {
    char *old = brk_now;
    if (brk_now + inc > &_heap_end) return (void *)-1;
    brk_now += inc;
    return old;
}
long heap_used(void) { return brk_now - &_heap_start; }

static volatile uint32_t wraps;
void SysTick_Handler(void) { ++wraps; }
unsigned long micros(void) {
    uint32_t w, v;
    do {
        w = wraps;
        v = SYST_CVR;
    } while (w != wraps);
    return (w * 0x1000000u + (0xFFFFFFu - v)) * 40u;
}

void Fault_Handler(void) {
    static const char msg[] = "FAULT\n";
    semihost(0x04, msg);
    _exit(1);
}

void Reset_Handler(void) {
    CPACR |= 0xFu << 20;
    __asm__ volatile("dsb\nisb");
    SYST_RVR = 0xFFFFFF;
    SYST_CVR = 0;
    SYST_CSR = 7;
    __libc_init_array();
    main();
    extern int printf(const char *, ...);
    extern int fflush(void *);
    printf("HEAP %ld\n", heap_used());
    fflush(0);
    _exit(0);
}
