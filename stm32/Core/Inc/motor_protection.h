/**
  ******************************************************************************
  * @file           : motor_protection.h
  * @brief          : Header for motor_protection.c file.
  ******************************************************************************
  */
#ifndef __MOTOR_PROTECTION_H
#define __MOTOR_PROTECTION_H

#include "stm32f0xx_hal.h"
#include "stm32f0xx_hal_adc.h"

extern ADC_HandleTypeDef adc_handle;

void ADC_GPIO_Init(void);
void ADC_Init(void);

#define ADC_GPIO_Port GPIOC
#define ADC_10_Pin    GPIO_PIN_0
#define ADC_11_Pin    GPIO_PIN_1
#define ADC_12_Pin    GPIO_PIN_2
#define ADC_13_Pin    GPIO_PIN_3
#define ADC_14_Pin    GPIO_PIN_4

#endif	// __MOTOR_PROTECTION_H
