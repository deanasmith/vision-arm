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

#define ADC_GPIO_Port    GPIOC
#define ADC_HIP_Pin      GPIO_PIN_0
#define ADC_HAND_Pin     GPIO_PIN_1
#define ADC_ELBOW_Pin    GPIO_PIN_2
#define ADC_WRIST_Pin    GPIO_PIN_3
#define ADC_SHOULDER_Pin GPIO_PIN_4

#define ADC_HIP_CHANNEL      ADC_CHANNEL_10
#define ADC_HAND_CHANNEL     ADC_CHANNEL_11
#define ADC_ELBOW_CHANNEL    ADC_CHANNEL_12
#define ADC_WRIST_CHANNEL    ADC_CHANNEL_13
#define ADC_SHOULDER_CHANNEL ADC_CHANNEL_14

#endif	// __MOTOR_PROTECTION_H
