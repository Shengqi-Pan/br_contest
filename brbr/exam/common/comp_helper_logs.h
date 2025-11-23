/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */

#pragma once
#include <iostream>

#define ANSI_COLOR_RED "\x1b[31m"
#define ANSI_COLOR_GREEN "\x1b[32m"
#define ANSI_COLOR_YELLOW "\x1b[33m"
#define ANSI_COLOR_BLUE "\x1b[34m"
#define ANSI_COLOR_MAGENTA "\x1b[35m"
#define ANSI_COLOR_CYAN "\x1b[36m"
#define ANSI_COLOR_RESET "\x1b[0m"

#define RED_MESSAGE(Message) ANSI_COLOR_RED << Message << ANSI_COLOR_RESET
#define GREEN_MESSAGE(Message) ANSI_COLOR_GREEN << Message << ANSI_COLOR_RESET
#define YELLOW_MESSAGE(Message) ANSI_COLOR_YELLOW << Message << ANSI_COLOR_RESET
#define BLUE_MESSAGE(Message) ANSI_COLOR_BLUE << Message << ANSI_COLOR_RESET
#define MAGENTA_MESSAGE(Message)                                               \
    ANSI_COLOR_MAGENTA << Message << ANSI_COLOR_RESET
#define CYAN_MESSAGE(Message) ANSI_COLOR_CYAN << Message << ANSI_COLOR_RESET

#define INFO_LABEL MAGENTA_MESSAGE("[ INFO ] ")
#define OK_LABEL GREEN_MESSAGE("[ OK       ] ")
#define WARNING_LABEL YELLOW_MESSAGE("[ WARNING  ] ")
#define ERROR_LABEL RED_MESSAGE("[ Error    ] ")

#define FAILED_PRINT(is_pass, N, H, W)                                         \
    if (!is_pass) {                                                            \
        std::cout << "[ Error    ] Run case mismatched when shape is: [" << N  \
                  << " " << H << " " << W << "].\n";                           \
    }

#define SUPA_CHECK(err)                                                        \
    if (err != suSuccess)                                                      \
        std::cout << "[INFO] SUPA runtime error in " << __FILE__ << ":"        \
                  << __LINE__ << " " << __FUNCTION__ << " error code(" << err  \
                  << "): " << suGetErrorString(err) << std::endl;

#define RESULT_PRINT(is_pass)                                                  \
    do {                                                                       \
        if (is_pass) {                                                         \
            std::cout << "[ OK       ] Case Passed!\n";                        \
        } else {                                                               \
            std::cout << "[ Error    ] Case Failed!\n";                        \
        }                                                                      \
    } while (0)
