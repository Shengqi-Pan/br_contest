/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */

#pragma once

#include <assert.h>
#include <cstdint>
#include <map>
#include <math.h>
#include <tuple>
#include <vector>

#include <supa.h>

enum TOL_STANDARD {
  MAD,      // mul + add
  ACCUM,    // accumulated add
  SFU,      // special math like exp/pow/log/sqrt/sin....
  ELE,      // elementwise
  IDENTITY, // data shuffle: reshape/permute
  DEFAULT = 999
};

template <typename E, TOL_STANDARD CLS> struct TOL {
  static constexpr float R_TOL = 0;
  static constexpr float A_TOL = 0;
};

// FP32
template <TOL_STANDARD CLS> struct TOL<FP32, CLS> {
  static constexpr float R_TOL = 1.3e-6;
  static constexpr float A_TOL = 1e-5;
};

template <> struct TOL<FP32, IDENTITY> {
  static constexpr float R_TOL = 0;
  static constexpr float A_TOL = 0;
};

///////////////////////////////////////////////
//////////////////  class A ///////////////////
///////////////////////////////////////////////

template <> struct TOL<BF16, MAD> {
  static constexpr float R_TOL = 0.016;
  static constexpr float A_TOL = 1e-3;
};

///////////////////////////////////////////////
//////////////////  class B ///////////////////
///////////////////////////////////////////////

template <> struct TOL<BF16, ACCUM> {
  static constexpr float R_TOL = 0.016;
  static constexpr float A_TOL = 1e-3;
};

///////////////////////////////////////////////
//////////////////  class C ///////////////////
///////////////////////////////////////////////

template <> struct TOL<BF16, SFU> {
  static constexpr float R_TOL = 0.016;
  static constexpr float A_TOL = 1e-5;
};

///////////////////////////////////////////////
//////////////////  class D ///////////////////
///////////////////////////////////////////////

template <> struct TOL<BF16, ELE> {
  static constexpr float R_TOL = 0.0079;
  static constexpr float A_TOL = 1e-5;
};

///////////////////////////////////////////////
////////////////  class E & F /////////////////
///////////////////////////////////////////////

template <> struct TOL<BF16, IDENTITY> {
  static constexpr float R_TOL = 0;
  static constexpr float A_TOL = 0;
};

///////////////////////////////////////////////
//////////////////  Default ///////////////////
///////////////////////////////////////////////

template <> struct TOL<BF16, DEFAULT> {
  static constexpr float R_TOL = 0.016;
  static constexpr float A_TOL = 1e-3;
};

template <typename EV, typename EI>
void insertMax(EV *maxArray, EI *maxIdx, size_t length, EV val, uint32_t idx) {
  if (val <= maxArray[length - 1]) {
    return;
  }
  EI i = -1, j = length - 1;
  while (j - i > 1) {
    if (val > maxArray[(i + j) / 2]) {
      j = (i + j) / 2;
    } else {
      i = (i + j) / 2;
    }
  }
  for (EI a = length - 1; a > j; a--) {
    maxArray[a] = maxArray[a - 1];
    maxIdx[a] = maxIdx[a - 1];
  }
  maxArray[j] = val;
  maxIdx[j] = idx;
}

/// \brief suTest checking logic
///
/// \tparam E Data type
/// \param a Testing data
/// \param b Gloden data
/// \param length Data length
/// \param rtol Relative tolerance
/// \param atol Absolute
/// \param verbose
/// \return true
/// \return false
template <TOL_STANDARD CLS = DEFAULT, typename E>
bool evalResv(E *a, E *b, size_t length, float rtol = TOL<E, CLS>::R_TOL,
              float atol = TOL<E, CLS>::A_TOL, bool verbose = true) {
  if (length == 0) {
    return true;
  }
  E maxV[32] = {0};
  memset(maxV, 0, 32 * sizeof(E));
  int maxI[32];
  for (int i = 0; i < 32; ++i) {
    maxI[i] = -1;
  }
  size_t mismatched_count = 0;
  bool pass = true;
  for (size_t n = 0; n < length; ++n) {
    E absV = 0, absT = 0;
    if ((std::is_same<E, BF16>::value || std::is_same<E, FP32>::value ||
         std::is_same<E, FP16>::value)) {
      if (((FP32)a[n] == INFINITY && (FP32)b[n] == INFINITY) ||
          ((FP32)a[n] == -INFINITY && (FP32)b[n] == -INFINITY)) {
        absV = (E)0.0;
      } else {
        absV = abs(a[n] - b[n]);
      }
      if (std::isnan((float)b[n]) && std::isnan((float)a[n])) {
        absT = (E)0.0;
        absV = (E)0.0;
      }
      if ((FP32)b[n] == INFINITY || (FP32)b[n] == -INFINITY) {
        absT = (E)0.0;
      } else {
        absT = atol + rtol * abs((float)b[n]);
      }
    } else {
      absV = a[n] > b[n] ? a[n] - b[n] : b[n] - a[n];
      absT = atol + abs(rtol * (float)b[n]);
    }
    if (std::isnan((float)absV)) {
      insertMax(maxV, maxI, 32, absV, n);
      ++mismatched_count;
    } else if (absV > absT) {
      insertMax(maxV, maxI, 32, absV, n);
      ++mismatched_count;
    }
  }
  pass = (0 == mismatched_count) ? true : false;
  double errRate = (double)(mismatched_count) / (double)length;
  if (verbose) {
    printf("------------- Compare Result -------------\n");
    printf("Rtol          : %.7f\n", rtol);
    printf("Atol          : %.7f\n", atol);
    printf("Total count   : %zu\n", length);
    printf("Mismatch count: %zu\n", mismatched_count);
    printf("Mismatch rate : %.3f%%\n", errRate * 100);
    if (!pass) {
      printf("Test failed! Printing out first 32 elements with max "
             "deviation:\n");
      printf("   i   |     a     |     b     |  abs(a - b)  |   "
             "tolerance   \n");
      printf("-------|-----------|-----------|--------------|------------"
             "-- \n");
      for (int i = 0; i < 32; i++) {
        if (maxI[i] == -1) {
          break;
        }
        E absT = atol + rtol * abs((float)b[maxI[i]]);
        printf("%7d|%11.7f|%11.7f|%11.7f   |%11.7f\n", maxI[i],
               (float)a[maxI[i]], (float)b[maxI[i]], (float)maxV[i],
               (float)absT);
      }
    }
    printf("------------------------------------------\n");
  }

  return pass;
}
