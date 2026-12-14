# R37 补充　把日期取整的影响算出来

[主文](R37_TWO_DAY.md)第 5 节给出长历史的首项。独立审查指出，把网格起点移动到真实的有效日期，可以把余项从粗略的 $O(v)$ 降到 $O(v^{4/3})$。下面继续计算该阶的系数。它随日期位置振荡，不能简单拟合为常数。

设 $\epsilon=v^{1/3}$，$f''+4xf=0$，$f(0)=1,f'(0)=0$，$L$ 为首个正零点，$b=f'(L)$。令 $\{z\}=z-\lfloor z\rfloor$。当 $v\downarrow0$ 且 $\liminf T\epsilon>L$ 时，有

$$
R_T(v)=2L\epsilon^2+
\left(\frac{2L^2}3-\frac{4}{b^2}\,\{L/\epsilon\}(1-\{L/\epsilon\})\right)\epsilon^4+O(\epsilon^5).
$$

**证明。** 记 $t=R_T(v)/(2\epsilon^2)$。由主文 $t\to L$。令 $n=\lceil t/\epsilon\rceil-1,\ \theta=t/\epsilon-n\in(0,1]$。对于充分小的 $\epsilon$，$n<T$。略去固定的早期零前缀。从 $x_j=(j+\theta)\epsilon$ 出发，有 $x_n=t$。主子式递推变为

$$
y_{j+1}-2y_j+y_{j-1}
 +\epsilon^2 \frac{4x_j}{1+2\epsilon^2x_j}\,y_j=0,
\qquad y_{-1}=y_0=1.
\tag{1}
$$

边界半径小于 1，连续性和严格前置主元说明 $y_n=0$。若 $t/\epsilon$ 是整数，选择 $\theta=1$ 正好对应略去系数为零的那一天。

在固定紧区间上，定义 $g=g_\theta$ 为下列初值问题的解。

$$
g''+4xg=8x^2 f-f^{(4)}/12=\tfrac{20}3 x^2 f+\tfrac23 f',\quad
g(0)=0,\quad
g'(0)=\tfrac23(3\theta^2-3\theta+1).
\tag{2}
$$

将 $f(x_j)+\epsilon^2 g(x_j)$ 代入 (1)，二阶项由 $f$ 的方程抵消，四阶项由 (2) 抵消。中央差分的余量是 $O(\epsilon^6)$。近原点 $f(x)=1-\tfrac23 x^3+O(x^6)$，故第零处位移误差为 $O(\epsilon^3)$，两个初值之差除以 $\epsilon$ 的误差因 $g'(0)$ 的选择降至 $O(\epsilon^3)$ 或更小。可将解平滑延拓到负的一个网格步长。所有估计对 $0\le\theta\le1$ 一致。用主文的一阶差分稳定性估计，单步斜率残差为 $O(\epsilon^5)$，在 $O(1/\epsilon)$ 步后

$$
0=y_n=f(t)+\epsilon^2g(t)+O(\epsilon^3).
$$

首零简单，因此先得 $t-L=O(\epsilon^2)$，再得 $t=L-\epsilon^2g(L)/b+O(\epsilon^3)$。令 $I=\int_0^L x^2 f(x)^2\,dx$。对 $fg'-f'g$ 积分，

$$
-b g(L)=g'(0)+\tfrac{20}3 I-\tfrac13.
$$

另对 $x^2 f'^2+4x^3 f^2$ 求导积分，用 $\int_0^L x f'^2\,dx=1/2+4I$，得到 $L^2 b^2=1+20 I$。代回可得
$-g(L)/b=L^2/3-2\theta(1-\theta)/b^2$。由于 $z\mapsto\{z\}(1-\{z\})$ 是连续的周期 Lipschitz 函数，即使跨过整数也可把 $t/\epsilon$ 换成 $L/\epsilon$，系数误差为 $O(\epsilon)$。乘回 $2\epsilon^2$ 即证。

**一个可区分的预言。** 分别让 $\epsilon=L/m$ 和 $\epsilon=L/(m+1/2)$，$m\to\infty$。将半径减掉首项再除以 $\epsilon^4$，两条子序列的极限相差 $1/b^2$。因此不存在对这两族同时有效的常系数二项展开。

[数值检查](../experiments/two_day/phase.py)以 $\epsilon=1/n$、$T=2n$ 测试 11 个日期网格，半径用 80 位二分区间计算。以下是一部分结果。「实际」为减首项后乘 $n^4$ 的值。「预测」只用上面的系数。脚本对这 11 个网格检查残差乘 $n$ 后小于 0.7，这个经验数值不作为渐近余项的统一界。

| $n$ | $\{nL\}$ | 实际 | 预测 |
|---:|---:|---:|---:|
| 8 | 0.01059 | 0.95729 | 1.03007 |
| 64 | 0.08472 | 0.93378 | 0.94170 |
| 256 | 0.33889 | 0.74805 | 0.74867 |
| 511 | 0.42646 | 0.72146 | 0.72160 |
| 512 | 0.67778 | 0.75646 | 0.75612 |
