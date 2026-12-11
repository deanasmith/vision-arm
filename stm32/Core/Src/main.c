/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* Includes ------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "stm32f0xx_hal.h"
#include "stm32f0xx_hal_gpio.h"
#include "stm32f0xx_hal_gpio_ex.h"
#include "stm32f0xx_hal_rcc.h"
#include "stm32f0xx_hal_rcc_ex.h"
#include "stm32f0xx_hal_uart.h"
#include "stm32f0xx_hal_tim.h"
#include "main.h"
#include "power_supply.h"
#include "motor_protection.h"

/* Private includes ----------------------------------------------------------*/

/* Private typedef -----------------------------------------------------------*/

/* Private define ------------------------------------------------------------*/
#define HIP_TIM_HANDLE       (tim1_handle)
#define HAND_TIM_HANDLE      (tim3_handle)
#define ELBOW_TIM_HANDLE     (tim3_handle)
#define WRIST_TIM_HANDLE     (tim3_handle)
#define SHOULDER_TIM_HANDLE  (tim3_handle)

#define HIP_TIM_CHANNEL      (TIM_CHANNEL_1)
#define HAND_TIM_CHANNEL     (TIM_CHANNEL_1)
#define ELBOW_TIM_CHANNEL    (TIM_CHANNEL_2)  // FIXME: This is wired as the writst. Also change in set_duty_cycle
#define WRIST_TIM_CHANNEL    (TIM_CHANNEL_3)  // FIXME: This is wired as the elbow. Also change in set_duty_cycle
#define SHOULDER_TIM_CHANNEL (TIM_CHANNEL_4)

/* Private macro -------------------------------------------------------------*/

/* Private variables ---------------------------------------------------------*/
UART_HandleTypeDef uart3_handle = {0};
TIM_HandleTypeDef  tim1_handle  = {0};
TIM_HandleTypeDef  tim3_handle  = {0};

JointPosition joint_ccrs = {0};

char err_message[100];

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);

// GPIO initialization
static void MX_GPIO_Init(void);
static void GPIO_Init(void);
static void USART3_GPIO_Init(void);
static void TIM1_GPIO_Init(void);
static void TIM3_GPIO_Init(void);

// Peripheral initialization
static void USART_Init(void);
static void TIM1_Init(void);
static void TIM3_Init(void);
static void configure_timers(void);
static void PSU_Init(void);

// Helper functions
static TIM_Base_InitTypeDef get_timer_init_struct(void);
static uint32_t parse_new_ccr(uint8_t *rx_bytes);
static void set_duty_cycle(TIM_HandleTypeDef *htim,
                           const uint32_t ccr,
                           uint32_t channel);

static uint32_t get_hand_ccr(const uint32_t ccr);

static int set_servo_from_uart(uint32_t uart_timeout);

// Test functions
static uint16_t test_ccr = TIMER_DEFAULT_CCR;
static void test_servos(uint16_t *ccr);

/* Private user code ---------------------------------------------------------*/

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{
  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* Configure the system clock */
  SystemClock_Config();

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  GPIO_Init();
  USART_Init();
  ADC_Init();
  TIM1_Init();
  TIM3_Init();
  configure_timers();

  HAL_TIM_PWM_Start(&HIP_TIM_HANDLE,      HIP_TIM_CHANNEL);
  HAL_TIM_PWM_Start(&HAND_TIM_HANDLE,     HAND_TIM_CHANNEL);
  HAL_TIM_PWM_Start(&ELBOW_TIM_HANDLE,    ELBOW_TIM_CHANNEL);
  HAL_TIM_PWM_Start(&WRIST_TIM_HANDLE,    WRIST_TIM_CHANNEL);
  HAL_TIM_PWM_Start(&SHOULDER_TIM_HANDLE, SHOULDER_TIM_CHANNEL);

  // TODO: Send the ARR to the computer vision code on startup to let it
  // calculate duty cycle CCR values instead for faster processing
  char    tx_buffer[100];
  uint8_t rx_buffer[100];

  // FIXME: These should be global so they're not scoped to some random function
  char *err_message = NULL;
  int err = 0;

  // Wait at least 5 seconds for the power supply to be plugged in
  HAL_Delay(5000);
  PSU_Init();
  HAL_Delay(1000);

  HAL_UART_Transmit(&uart3_handle, (uint8_t *)"Entering main loop\n", strlen("Entering main loop\n"), UART_DEFAULT_TIMEOUT);

  // while(1) {
  //   test_servos(NULL);
  //   HAL_Delay(1000);
  // }

  // int32_t adc_total = 0;
  // int16_t adc_baseline = 2048;
  //
  // while (1) {
  //
  //   for (int i = 0; i < 400; i++) {
  //     int32_t adc_val = (uint32_t)HAL_ADC_GetValue(&adc_handle);
  //     int32_t new_val = adc_val - adc_baseline;
  //
  //     if (new_val > 2) {
  //       adc_total += new_val;
  //
  //       snprintf(tx_buffer, sizeof(tx_buffer), "new_val is '%4d', adc_val is '%4d', adc_total is %d\n", new_val, adc_val, adc_total);
  //       HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, strlen(tx_buffer), UART_DEFAULT_TIMEOUT);
  //     }
  //
  //     HAL_Delay(1);
  //   }
  //
  //   set_duty_cycle(&WRIST_TIM_HANDLE, SERVO_MIN_CCR, WRIST_TIM_CHANNEL);
  //
  //   test_servos(NULL);
  // }

  /* Infinite loop */
  while (1)
  {
    err = set_servo_from_uart(UART_DEFAULT_TIMEOUT);

    if (err)
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)err_message, (size_t)strlen(err_message), UART_DEFAULT_TIMEOUT);
  }
}


/**
 * @brief Receives a servo command over UART and executes it
 * @param uart_timeout A timeout in ms for UART TX and RX
 * @retval 0 if the command was executed successfully; otherwise, non-0
 * @note If this command failed, an error message is placed in `err_message`
 */
static int set_servo_from_uart(uint32_t uart_timeout)
{
  uint8_t rx_buffer[3];
  HAL_UART_Receive(&uart3_handle, rx_buffer, sizeof(rx_buffer), uart_timeout);

  ServoCommand command = {0};
  command.joint_id = (Joint)rx_buffer[0];

  uint32_t err = 0;
  char tx_buffer[100];

  switch (command.joint_id) {
    case JOINT_HIP:
      snprintf((char *)tx_buffer, sizeof(tx_buffer), "Joint ID is '%d' (HIP)\n", JOINT_HIP);
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, (size_t)strlen(tx_buffer), uart_timeout);

      command.joint_handle  = &HIP_TIM_HANDLE;
      command.joint_channel = HIP_TIM_CHANNEL;
      break;
    case JOINT_HAND:
      snprintf((char *)tx_buffer, sizeof(tx_buffer), "Joint ID is '%d' (HAND)\n", JOINT_HAND);
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, (size_t)strlen(tx_buffer), uart_timeout);

      command.joint_handle  = &HAND_TIM_HANDLE;
      command.joint_channel = HAND_TIM_CHANNEL;
      break;
    case JOINT_ELBOW:
      snprintf((char *)tx_buffer, sizeof(tx_buffer), "Joint ID is '%d' (ELBOW)\n", JOINT_ELBOW);
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, (size_t)strlen(tx_buffer), uart_timeout);

      command.joint_handle  = &ELBOW_TIM_HANDLE;
      command.joint_channel = ELBOW_TIM_CHANNEL;
      break;
    case JOINT_WRIST:
      snprintf((char *)tx_buffer, sizeof(tx_buffer), "Joint ID is '%d' (WRIST)\n", JOINT_WRIST);
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, (size_t)strlen(tx_buffer), uart_timeout);

      command.joint_handle  = &WRIST_TIM_HANDLE;
      command.joint_channel = WRIST_TIM_CHANNEL;
      break;
    case JOINT_SHOULDER:
      snprintf((char *)tx_buffer, sizeof(tx_buffer), "Joint ID is '%d' (SHOULDER)\n", JOINT_SHOULDER);
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, (size_t)strlen(tx_buffer), uart_timeout);

      command.joint_handle  = &SHOULDER_TIM_HANDLE;
      command.joint_channel = SHOULDER_TIM_CHANNEL;
      break;
    default:
      err = 1;
      strcpy(err_message, "Invalid joint ID\n");
      HAL_UART_Transmit(&uart3_handle, (uint8_t *)err_message, (size_t)strlen(err_message), uart_timeout);
  }

  if (err) {
    strcpy(err_message, "Unable to parse joint ID or joint channel\n");
    HAL_UART_Transmit(&uart3_handle, (uint8_t *)err_message, (size_t)strlen(err_message), uart_timeout);
  }
  else {
    command.target_ccr = parse_new_ccr(rx_buffer);

    snprintf((char *)tx_buffer, sizeof(tx_buffer), "Setting CCR to '%d'\n", command.target_ccr);
    HAL_UART_Transmit(&uart3_handle, (uint8_t *)tx_buffer, (size_t)strlen(tx_buffer), uart_timeout);

    set_duty_cycle(command.joint_handle, command.target_ccr, command.joint_channel);
  }

  return err;
}


/**
 * @brief Test all servos by rotating between min and max angles
 * @param ccr The target CCR for all servos. If `ccr` is NULL, a default value
 *        is used instead
 * @retval None
 */
static void test_servos(uint16_t *ccr)
{
  if (ccr == NULL)
    test_ccr = (test_ccr - 100 > SERVO_MIN_CCR) ? test_ccr - 100 : SERVO_MAX_CCR;
  else
    test_ccr = *ccr;
  // if (test_ccr == SERVO_MAX_CCR)
  //   test_ccr = SERVO_MIN_CCR;
  // else
  //   test_ccr = SERVO_MAX_CCR;

  set_duty_cycle(&HIP_TIM_HANDLE,      test_ccr, HIP_TIM_CHANNEL);
  set_duty_cycle(&HAND_TIM_HANDLE,     test_ccr, HAND_TIM_CHANNEL);
  set_duty_cycle(&ELBOW_TIM_HANDLE,    test_ccr, ELBOW_TIM_CHANNEL);
  set_duty_cycle(&WRIST_TIM_HANDLE,    test_ccr, WRIST_TIM_CHANNEL);
  set_duty_cycle(&SHOULDER_TIM_HANDLE, test_ccr, SHOULDER_TIM_CHANNEL);
}


/**
  * @brief Initialize GPIO
  * @param None
  * @retval None
  */
static void GPIO_Init(void)
{
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOC_CLK_ENABLE();

  USART3_GPIO_Init();
  ADC_GPIO_Init();
  TIM1_GPIO_Init();
  TIM3_GPIO_Init();
  PSU_GPIO_Init();
}


/**
  * @brief Initialize USART GPIO pins
  * @param None
  * @retval None
  */
static void USART3_GPIO_Init(void)
{
  GPIO_InitTypeDef uart_init_struct = {0};

  // Initialize UART TX pin
  uart_init_struct.Pin       = USART3_TX_Pin;
  uart_init_struct.Mode      = GPIO_MODE_AF_PP;
  uart_init_struct.Pull      = GPIO_NOPULL;
  uart_init_struct.Speed     = GPIO_SPEED_FREQ_LOW;
  uart_init_struct.Alternate = GPIO_AF4_USART3;

  HAL_GPIO_Init(USART3_GPIO_Port, &uart_init_struct);

  // Initialize UART RX pin
  uart_init_struct.Pin       = USART3_RX_Pin;
  uart_init_struct.Mode      = GPIO_MODE_AF_OD;
  uart_init_struct.Pull      = GPIO_NOPULL;
  uart_init_struct.Speed     = GPIO_SPEED_FREQ_LOW;
  uart_init_struct.Alternate = GPIO_AF4_USART3;

  HAL_GPIO_Init(USART3_GPIO_Port, &uart_init_struct);
}


/**
 * @brief Initailize TIM1 GPIO pins
 * @param None
 * @retval None
 */
static void TIM1_GPIO_Init(void)
{
  GPIO_InitTypeDef tim1_init_struct = {0};

  tim1_init_struct.Pin       = TIM1_CH1_Pin;
  tim1_init_struct.Mode      = GPIO_MODE_AF_PP;
  tim1_init_struct.Pull      = GPIO_NOPULL;
  tim1_init_struct.Speed     = GPIO_SPEED_FREQ_LOW;
  tim1_init_struct.Alternate = GPIO_AF2_TIM1;

  HAL_GPIO_Init(TIM1_GPIO_Port, &tim1_init_struct);
}


/**
 * @brief Initailize TIM3 GPIO pins
 * @param None
 * @retval None
 */
static void TIM3_GPIO_Init(void)
{
  GPIO_InitTypeDef tim3_init_struct = {0};

  tim3_init_struct.Pin =
    TIM3_CH1_Pin |
    TIM3_CH2_Pin |
    TIM3_CH3_Pin |
    TIM3_CH4_Pin;

  tim3_init_struct.Mode      = GPIO_MODE_AF_PP;
  tim3_init_struct.Pull      = GPIO_NOPULL;
  tim3_init_struct.Speed     = GPIO_SPEED_FREQ_LOW;
  tim3_init_struct.Alternate = GPIO_AF0_TIM3;

  HAL_GPIO_Init(TIM3_GPIO_Port, &tim3_init_struct);
}


/**
  * @brief Initialize USART peripheral in UART mode
  * @param None
  * @retval None
  */
static void USART_Init(void)
{
  __HAL_RCC_USART3_CLK_ENABLE();

  UART_InitTypeDef uart_init_struct = {0};

  uart_init_struct.BaudRate   = 115200U;
  uart_init_struct.WordLength = UART_WORDLENGTH_8B;
  uart_init_struct.StopBits   = UART_STOPBITS_1;
  uart_init_struct.Parity     = UART_PARITY_NONE;
  uart_init_struct.Mode       = UART_MODE_TX_RX;

  // Setup uart3_handle struct
  uart3_handle.Instance = USART3;
  uart3_handle.Init     = uart_init_struct;

  HAL_UART_Init(&uart3_handle);
}


/**
 * @brief Initialize TIM1 peripheral in PWM output mode
 * @param None
 * @retval None
 */
static void TIM1_Init(void)
{
  __HAL_RCC_TIM1_CLK_ENABLE();

  tim1_handle.Instance = TIM1;
  tim1_handle.Init     = get_timer_init_struct();
  tim1_handle.Channel  = TIM_CHANNEL_1;

  HAL_TIM_PWM_Init(&tim1_handle);
}


/**
 * @brief Initialize TIM3 peripheral in PWM output mode
 * @param None
 * @retval None
 */
static void TIM3_Init(void)
{
  __HAL_RCC_TIM3_CLK_ENABLE();

  tim3_handle.Instance = TIM3;
  tim3_handle.Init     = get_timer_init_struct();
  tim3_handle.Channel  =
    TIM_CHANNEL_1 |
    TIM_CHANNEL_2 |
    TIM_CHANNEL_3 |
    TIM_CHANNEL_4;

  HAL_TIM_PWM_Init(&tim3_handle);
}


/**
 * @brief Returns a timer init struct for baseline PWM setup
 * @param None
 * @retval A timer init struct for baseline PWM setup
 */
static TIM_Base_InitTypeDef get_timer_init_struct(void)
{
  // TODO: Set the prescaler and ARR values dynamically
  // HAL_RCC_GetPCLK1Freq();

  // Set the timer to 50 Hz with an 48MHz PCLK
  // PCLK = 48 MHz
  // f_target = 50 Hz
  // PSC = 14   // This is the minimum for ARR to be within the 16-bit register
  // ARR = PCLK/((PSC + 1)*f_target)  // ARR == 64000
  TIM_Base_InitTypeDef timer_init_struct = {0};

  timer_init_struct.Prescaler         = TIMER_PSC;
  timer_init_struct.CounterMode       = TIM_COUNTERMODE_UP;
  timer_init_struct.Period            = TIMER_ARR;
  timer_init_struct.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_ENABLE;

  return timer_init_struct;
}


/**
 * @brief Configure timer peripherals for default PWM settings
 * @param None
 * @retval None
 */
static void configure_timers(void)
{
  TIM_OC_InitTypeDef timer_config = {0};

  timer_config.OCMode     = TIM_OCMODE_PWM1;
  timer_config.Pulse      = TIMER_DEFAULT_CCR;
  timer_config.OCPolarity = TIM_OCPOLARITY_HIGH;

  HAL_TIM_PWM_ConfigChannel(&HIP_TIM_HANDLE,      &timer_config, HIP_TIM_CHANNEL);
  HAL_TIM_PWM_ConfigChannel(&HAND_TIM_HANDLE,     &timer_config, HAND_TIM_CHANNEL);
  HAL_TIM_PWM_ConfigChannel(&ELBOW_TIM_HANDLE,    &timer_config, ELBOW_TIM_CHANNEL);
  HAL_TIM_PWM_ConfigChannel(&WRIST_TIM_HANDLE,    &timer_config, WRIST_TIM_CHANNEL);
  HAL_TIM_PWM_ConfigChannel(&SHOULDER_TIM_HANDLE, &timer_config, SHOULDER_TIM_CHANNEL);

  joint_ccrs.hip_ccr      = timer_config.Pulse;
  joint_ccrs.hand_ccr     = timer_config.Pulse;
  joint_ccrs.elbow_ccr    = timer_config.Pulse;
  joint_ccrs.wrist_ccr    = timer_config.Pulse;
  joint_ccrs.shoulder_ccr = timer_config.Pulse;
}


/**
 * @brief Parses the second and third bytes of a buffer as a 16-bit integer
 * @note The two bytes are assumed to be in big endian order (`buffer[1]` holds
 *       the MSBs and `buffer[2]` holds the LSBs)
 * @param buffer The buffer to parse the seconds and third bytes of
 * @retval The bitwise concatenation of the second and third bytes of `buffer`
 */
static uint32_t parse_new_ccr(uint8_t *buffer)
{
  if (sizeof(buffer) < 3)
    return 0;

  return (buffer[1] << 8) | buffer[2];
}


/**
 * @brief Sets the duty cycle for an initialized PWM timer
 * @param htim TIM PWM handle
 * @param ccr The new CCR value for the timer
 * @param channel The channel to set the duty cycle for. See @ref
 *        HAL_TIM_PWM_ConfigChannel for valid values
 *
 * @retval None
 */
static void set_duty_cycle(TIM_HandleTypeDef *htim,
                           const uint32_t ccr,
                           uint32_t channel)
{
  TIM_OC_InitTypeDef timer_config = {0};

  timer_config.OCMode     = TIM_OCMODE_PWM1;
  timer_config.OCPolarity = TIM_OCPOLARITY_HIGH;

  if (htim == &HIP_TIM_HANDLE && channel == HIP_TIM_CHANNEL) {
    timer_config.Pulse = ccr;
    joint_ccrs.hip_ccr = ccr;
  }
  else if (htim == &HAND_TIM_HANDLE && channel == HAND_TIM_CHANNEL) {
    timer_config.Pulse = get_hand_ccr(ccr);
    joint_ccrs.hand_ccr = ccr;
  }
  else if (htim == &ELBOW_TIM_HANDLE && channel == ELBOW_TIM_CHANNEL) {
    timer_config.Pulse = ccr;
    joint_ccrs.wrist_ccr = ccr; // FIXME: This was reversed
  }
  else if (htim == &WRIST_TIM_HANDLE && channel == WRIST_TIM_CHANNEL) {
    timer_config.Pulse = ccr;
    joint_ccrs.elbow_ccr = ccr; // FIXME: This was reversed
  }
  else {
    timer_config.Pulse = ccr;
    joint_ccrs.shoulder_ccr = ccr;
  }

  HAL_TIM_PWM_ConfigChannel(htim, &timer_config, channel);
}


/**
 * @brief Returns a valid duty cycle for the hand joint
 * @param ccr The new CCR value for the hand
 *
 * @retval A valid duty cycle for the hand joint
 */
static uint32_t get_hand_ccr(const uint32_t ccr)
{
  bool collides_with_base = (joint_ccrs.shoulder_ccr >= DUTY_TO_CCR(0.95)
                            && joint_ccrs.elbow_ccr > DUTY_TO_CCR(0.6))
                         || (joint_ccrs.shoulder_ccr >= DUTY_TO_CCR(0.7)
                            && joint_ccrs.elbow_ccr > DUTY_TO_CCR(0.95));

  bool collides_with_shoulder = joint_ccrs.shoulder_ccr <= DUTY_TO_CCR(0.2)
                             && joint_ccrs.elbow_ccr <= DUTY_TO_CCR(0.2);

  if (collides_with_base && ccr < HAND_LIMIT_CCR)
    return HAND_LIMIT_CCR;

  if (collides_with_shoulder && ccr < HAND_LIMIT_CCR)
    return HAND_LIMIT_CCR;

  if (ccr < HAND_MIN_CCR)
    return HAND_MIN_CCR;

  return ccr;
}


/**
 * @brief Initialize power supply
 * @param None
 * @retval None
 */
static void PSU_Init(void)
{
  char *message = "Switching on PSU\n";
  HAL_UART_Transmit(&uart3_handle, (uint8_t *)message, strlen(message), UART_DEFAULT_TIMEOUT);

  PSU_SwitchOn();

  message = "Waiting for PSU to stabilize\n";

  // Wait for the power supply stablize
  while (!PSU_isStable) {
    HAL_Delay(100);
    HAL_UART_Transmit(&uart3_handle, (uint8_t *)message, strlen(message), UART_DEFAULT_TIMEOUT);
    PSU_CheckPowerGood();
  }

  message = "PSU is stable\n";
  HAL_UART_Transmit(&uart3_handle, (uint8_t *)message, strlen(message), UART_DEFAULT_TIMEOUT);
}


/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOC, NCS_MEMS_SPI_Pin|EXT_RESET_Pin|LD3_Pin|LD6_Pin
                          |LD4_Pin|LD5_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pins : NCS_MEMS_SPI_Pin EXT_RESET_Pin LD3_Pin LD6_Pin
                           LD4_Pin LD5_Pin */
  GPIO_InitStruct.Pin = NCS_MEMS_SPI_Pin|EXT_RESET_Pin|LD3_Pin|LD6_Pin
                          |LD4_Pin|LD5_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  /*Configure GPIO pins : MEMS_INT1_Pin MEMS_INT2_Pin */
  GPIO_InitStruct.Pin = MEMS_INT1_Pin|MEMS_INT2_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_EVT_RISING;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  /*Configure GPIO pin : B1_Pin */
  GPIO_InitStruct.Pin = B1_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_EVT_RISING;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(B1_GPIO_Port, &GPIO_InitStruct);

  /*Configure GPIO pins : PA2 PA3 PA6 PA7 */
  GPIO_InitStruct.Pin = GPIO_PIN_2|GPIO_PIN_3|GPIO_PIN_6|GPIO_PIN_7;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  GPIO_InitStruct.Alternate = GPIO_AF3_TSC;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /*Configure GPIO pins : PB0 PB1 */
  GPIO_InitStruct.Pin = GPIO_PIN_0|GPIO_PIN_1;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  GPIO_InitStruct.Alternate = GPIO_AF3_TSC;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /*Configure GPIO pins : I2C2_SCL_Pin I2C2_SDA_Pin */
  GPIO_InitStruct.Pin = I2C2_SCL_Pin|I2C2_SDA_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_OD;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
  GPIO_InitStruct.Alternate = GPIO_AF1_I2C2;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /*Configure GPIO pins : SPI2_SCK_Pin SPI2_MISO_Pin SPI2_MOSI_Pin */
  GPIO_InitStruct.Pin = SPI2_SCK_Pin|SPI2_MISO_Pin|SPI2_MOSI_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
  GPIO_InitStruct.Alternate = GPIO_AF0_SPI2;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

}


/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL6;
  RCC_OscInitStruct.PLL.PREDIV = RCC_PREDIV_DIV1;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_1) != HAL_OK)
  {
    Error_Handler();
  }
}


/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
        // printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
