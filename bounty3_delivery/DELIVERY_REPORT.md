# v1 验收报告

最终提交 cf3779dfc9e3e673b585ba7199695c1e01c7fddd。实测为 Exp51b-r2，十场同库 10/10 通过。[逐场表](metrics_summary.md) · [完整分析](report.md)

## M20

六场 gap 在 0.808118–0.882987 m 之间。全量离线 0.833945 m、在线 0.882987 m，相对官方降低 70.95% 和 89.23%。四种掩码均按离线输入评估，官方缺少同口径记录。十场溢出、零匹配、同步队列溢出均为 0。在线输入仍有未接收帧，详见逐场报告。

![M20 六场](figures/m20_6cases_comparison.png)

## LibraryF

在线 skip0 / skip2 均四墙有效，RMS 0.428° / 1.031°，dz90 0.086 / 0.118 m，离散复访 2.586 / 2.367 m。主楼轮廓清晰，东弯主地面连续，回程较官方收拢。西北侧轻微齿点和北沿微斜仍在。skip0 距 2.60 m 门限仅余 1.42 cm。图中固定窗口会裁去官方 skip0 在线部分回程，数值采用完整轨迹。

![四场总图](figures/libraryf_4cases_topdown.png)

![东弯剖面](figures/libraryf_east_bend_profile.png)

离线 skip0 / skip2 RMS 为 1.855° / 1.729°。相对父提交的 O0，skip0 从 0.598° 升至 1.855°，NW 误差 3.195°，内外平行线仍可见。dz90 从 0.517 降至 0.332 m。离线路径未改变，miao 并行浮点累加次序存在非确定性，单次复测无法确认波动来源。十场 PCM defer 零命中，无法把改善归因于该门控。保留 DIAG 日志用于回溯，未剔除诊断逻辑。

[全局](figs/online_plan.png) · [西北](figs/online_nw.png) · [东弯](figs/online_z.png) · [回程](figs/online_return.png) · [离线西北](figs/offline_nw.png)
