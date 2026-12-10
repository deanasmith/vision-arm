/**
  ******************************************************************************
  * @file           : motor_protection.c
  * @brief          : Protects motors from overcurrent
  ******************************************************************************
  */

#include "motor_protection.h"
#include "stm32f072xb.h"
#include "stm32f0xx.h"
#include "stm32f0xx_hal.h"
#include "stm32f0xx_hal_gpio.h"
#include "stm32f0xx_hal_adc.h"
#include "stm32f0xx_hal_adc_ex.h"
#include "stm32f0xx_hal_rcc.h"

ADC_HandleTypeDef adc_handle = (ADC_HandleTypeDef){0};

void ADC_ConfigChannels(void);

/**
 * @brief Initailize ADC GPIO pins
 * @param None
 * @retval None
 */
void ADC_GPIO_Init(void)
{
  GPIO_InitTypeDef adc_init_struct = {0};

  adc_init_struct.Pin =
    ADC_HIP_Pin   |
    ADC_HAND_Pin  |
    ADC_ELBOW_Pin |
    ADC_WRIST_Pin |
    ADC_SHOULDER_Pin;

  adc_init_struct.Mode  = GPIO_MODE_ANALOG;
  adc_init_struct.Pull  = GPIO_NOPULL;
  adc_init_struct.Speed = GPIO_SPEED_FREQ_LOW;

  HAL_GPIO_Init(ADC_GPIO_Port, &adc_init_struct);
}

/**
 * @brief Initialize the ADC peripheral for Hall effect sensors
 * @param None
 * @retval None
 */
void ADC_Init(void)
{
  __HAL_RCC_ADC1_CLK_ENABLE();

  ADC_InitTypeDef adc_init_struct = {0};

  adc_init_struct.ClockPrescaler        = ADC_CLOCK_SYNC_PCLK_DIV4;
  adc_init_struct.Resolution            = ADC_RESOLUTION_12B;
  adc_init_struct.DataAlign             = ADC_DATAALIGN_RIGHT;
  adc_init_struct.ScanConvMode          = ADC_SCAN_DIRECTION_FORWARD;
  adc_init_struct.EOCSelection          = ADC_EOC_SEQ_CONV; // Only generate IRQ on EOS, not EOC
  adc_init_struct.LowPowerAutoWait      = DISABLE;
  adc_init_struct.LowPowerAutoPowerOff  = DISABLE;
  adc_init_struct.ContinuousConvMode    = ENABLE; // Enable constant conversions
  adc_init_struct.DiscontinuousConvMode = DISABLE;
  adc_init_struct.ExternalTrigConv      = ADC_SOFTWARE_START; // No external trigger
  adc_init_struct.Overrun               = ADC_OVR_DATA_OVERWRITTEN;
  adc_init_struct.SamplingTimeCommon    = ADC_SAMPLETIME_1CYCLE_5;

  adc_handle.Instance = ADC1;
  adc_handle.Init     = adc_init_struct;

  HAL_ADC_Init(&adc_handle);
  HAL_ADCEx_Calibration_Start(&adc_handle);
  ADC_ConfigChannels();
  HAL_ADC_Start(&adc_handle);
}

/**
 * @brief Configure an ADC channel for each joint
 * @param None
 * @retval None
 */
void ADC_ConfigChannels(void)
{
  ADC_ChannelConfTypeDef channel_config = {0};

  channel_config.Rank = ADC_RANK_CHANNEL_NUMBER;

  // channel_config.Channel = ADC_HIP_CHANNEL;
  // HAL_ADC_ConfigChannel(&adc_handle, &channel_config);
  //
  channel_config.Channel = ADC_HAND_CHANNEL;
  HAL_ADC_ConfigChannel(&adc_handle, &channel_config);
  //
  // channel_config.Channel = ADC_ELBOW_CHANNEL;
  // HAL_ADC_ConfigChannel(&adc_handle, &channel_config);
  //
  // channel_config.Channel = ADC_WRIST_CHANNEL;
  // HAL_ADC_ConfigChannel(&adc_handle, &channel_config);
  //
  // channel_config.Channel = ADC_SHOULDER_CHANNEL;
  // HAL_ADC_ConfigChannel(&adc_handle, &channel_config);
}
