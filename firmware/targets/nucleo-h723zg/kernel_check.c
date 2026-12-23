/* Not a program to run: it proves that the device files, the core headers and the kernel
   build together under the firmware's flags. Two static tasks, a static queue, and a timer
   interrupt that notifies a task. */
#include "stm32h7xx.h"

#include "FreeRTOS.h"
#include "queue.h"
#include "task.h"

static StaticTask_t link_tcb, report_tcb;
static StackType_t link_stack[512], report_stack[256];
static TaskHandle_t link_task;
static StaticQueue_t queue_cb;
static uint8_t queue_store[8 * sizeof(uint32_t)];
static QueueHandle_t queue;
static volatile uint32_t served;

void kernel_assert_failed(void)
{
    __disable_irq();
    for (;;) {
    }
}

void vApplicationStackOverflowHook(TaskHandle_t task, char *name)
{
    (void)task;
    (void)name;
    kernel_assert_failed();
}

void TIM2_IRQHandler(void)
{
    BaseType_t woken = pdFALSE;
    TIM2->SR = ~TIM_SR_CC1IF;
    vTaskNotifyGiveFromISR(link_task, &woken);
    portYIELD_FROM_ISR(woken);
}

static void link_fn(void *arg)
{
    (void)arg;
    for (;;) {
        uint32_t request;
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        served++;
        (void)xQueueReceive(queue, &request, 0);
    }
}

static void report_fn(void *arg)
{
    (void)arg;
    for (;;) {
        uint32_t request = served;
        (void)xQueueSend(queue, &request, 0);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

int main(void)
{
    queue = xQueueCreateStatic(8, sizeof(uint32_t), queue_store, &queue_cb);
    link_task = xTaskCreateStatic(link_fn, "link", 512, 0, 4, link_stack, &link_tcb);
    (void)xTaskCreateStatic(report_fn, "report", 256, 0, 1, report_stack, &report_tcb);
    NVIC_SetPriority(TIM2_IRQn, 5);
    NVIC_EnableIRQ(TIM2_IRQn);
    vTaskStartScheduler();
    for (;;) {
    }
}
