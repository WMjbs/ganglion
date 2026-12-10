/* 5분 따라 하기: 증명된 망(fan_net)을 if/else 규칙(fan_rules)과 나란히 돌린다. */
#include <stdio.h>
#include "fan.h"

int main(void) {
    int32_t temps[] = {20, 45, 70, 95, 50, 50, 30};
    int32_t resets[] = {0, 0, 0, 0, 0, 1, 0};
    int32_t locked = 0;                      /* 상태: 입력 벡터 끝에 넣고, 출력 끝에서 다음 값을 받는다 */
    for (int t = 0; t < 7; t++) {
        int32_t x[3] = {temps[t], resets[t], locked};
        int32_t y[5], r[5];
        fan_net(x, y);
        fan_rules(x, r);
        int same = 1;
        for (int i = 0; i < 5; i++) same &= y[i] == r[i];
        printf("temp %3d reset %d -> speed %s alarm %d locked %d  %s\n", temps[t], resets[t],
               y[0] ? "off" : y[1] ? "low" : "high", y[3], y[4], same ? "(rules agree)" : "(DIFFERENT)");
        locked = y[4];
    }
    return 0;
}
