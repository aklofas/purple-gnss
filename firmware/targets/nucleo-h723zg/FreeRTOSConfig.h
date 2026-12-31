/* Kernel configuration: preemptive, a 1 kHz tick, every object statically allocated. */
#ifndef FREERTOS_CONFIG_H
#define FREERTOS_CONFIG_H

#include <stdint.h>

extern uint32_t SystemCoreClock;
void kernel_assert_failed(void);
void kernel_switched_out(void *task);

#define configUSE_PREEMPTION 1
#define configCPU_CLOCK_HZ SystemCoreClock
#define configTICK_RATE_HZ 1000
#define configTICK_TYPE_WIDTH_IN_BITS TICK_TYPE_WIDTH_32_BITS
#define configMAX_PRIORITIES 5
#define configMINIMAL_STACK_SIZE 128
#define configMAX_TASK_NAME_LEN 8
#define configUSE_IDLE_HOOK 0
#define configUSE_TICK_HOOK 0
#define configUSE_MUTEXES 0
#define configUSE_TIMERS 0
#define configUSE_TASK_NOTIFICATIONS 1
#define configTASK_NOTIFICATION_ARRAY_ENTRIES 2

/* No heap: the application supplies every task's and queue's memory, the kernel its idle
   task's. */
#define configSUPPORT_STATIC_ALLOCATION 1
#define configSUPPORT_DYNAMIC_ALLOCATION 0
#define configKERNEL_PROVIDED_STATIC_MEMORY 1

#define configCHECK_FOR_STACK_OVERFLOW 2
#define configASSERT(x) do { if (!(x)) { kernel_assert_failed(); } } while (0)

/* Sixteen interrupt priority levels, 0 the most urgent. An interrupt that calls the kernel
   runs at level 5 or a higher number; levels 0 to 4 are masked by it only for the three
   instructions in which the port sets its mask. */
#define configPRIO_BITS 4
#define configKERNEL_INTERRUPT_PRIORITY (15 << (8 - configPRIO_BITS))
#define configMAX_SYSCALL_INTERRUPT_PRIORITY (5 << (8 - configPRIO_BITS))

/* With vTaskSuspend a wait without a limit is one. */
#define INCLUDE_vTaskDelay 1
#define INCLUDE_vTaskSuspend 1
/* The least a task's stack has had free: the program prints it at a run's end. */
#define INCLUDE_uxTaskGetStackHighWaterMark 1

/* The program keeps each task's processor time: told where a task is switched out. */
#define traceTASK_SWITCHED_OUT() kernel_switched_out(pxCurrentTCB)

/* The port's three handlers under the names of the device's vector table. */
#define vPortSVCHandler SVC_Handler
#define xPortPendSVHandler PendSV_Handler
#define xPortSysTickHandler SysTick_Handler

#endif
