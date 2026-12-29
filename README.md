# 凸优化大作业归档

主要实验使用 Australian 二分类数据，分别求解 LASSO 和 Logistic＋L1，满足任务书对 LIBSVM 二分类问题的要求。Bodyfat 保留连续标签，相关 LASSO 步长和正则化参数实验作为回归补充实验。实验比较固定、回溯和衰减三种步长，已有结果可直接查看。

## 1. 文件放在哪里

我把代码、数据、结果和图表分开放在“实验”文件夹下。下面说的“提交目录”，就是本 README 所在的文件夹。移动整个作业文件夹时，里面的层级保持不变即可：

```text
提交目录/
├─ README.md
├─ 依赖版本清单.txt
└─ 实验/
   ├─ 代码/proximal_project/
   │  └─ practice/
   ├─ 数据集/
   │  ├─ bodyfat/bodyfat_scale
   │  └─ australian/australian_scale
   ├─ 结果/
   │  ├─ LASSO/bodyfat/
   │  ├─ LASSO/australian/
   │  ├─ Logistic_L1/australian/
   │  ├─ 重复计时/20261219_010950_867058/
   │  └─ 实验汇总/20261219_010950_867058/
   └─ 图表/
      ├─ LASSO/bodyfat/
      ├─ LASSO/australian/
      ├─ LASSO/基础练习/
      └─ Logistic_L1/australian/
```


Australian 为690个样本、14个特征，用于二分类主要实验；Bodyfat 为252个样本、14个特征，用于回归补充实验。数据使用官方 scale 版本，保留稀疏格式，不额外标准化、不添加截距，全部样本用于优化实验。数据来源：[LIBSVM bodyfat](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression.html#bodyfat)、[LIBSVM Australian](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#australian)。

## 2. 运行前的环境配置

本次实验使用 Windows 11 和 Python 3.12.16，主要用到 NumPy、SciPy、Matplotlib、scikit-learn、CVXPY 和 MOSEK。各个包的版本列在 `依赖版本清单.txt` 中，Python 自带的标准库不需要另外安装。

下面的命令都以 PowerShell 为例。运行前，先把引号里的提示文字换成自己电脑上的实际路径：

```powershell
Set-Location '提交目录的完整路径'
$Python = '已配置依赖的Python环境中python.exe的完整路径'
```

后面的命令都从提交目录根目录运行。Python 环境放在其他位置也可以，只要 `$Python` 指向配置好依赖的解释器，不需要把整个环境复制到作业文件夹里。

如果电脑上还没有安装这些依赖，可以先准备 Python 3.12 环境，再执行：

```powershell
& $Python -m pip install -r './依赖版本清单.txt'
```

这份清单记录的是实验用到的主要包及版本，其他间接依赖由安装工具处理。我没有另外新建环境验证安装过程，所以它不是完整的环境锁文件。使用 VS Code 时，也需要选择与 `$Python` 相同的解释器。

## 3. MOSEK 许可证设置

实验中用 MOSEK 的求解结果作对照。如果要重新运行这部分，需要在自己的电脑上准备有效许可证，并在运行脚本的同一个终端中设置路径：

```powershell
$env:MOSEKLM_LICENSE_FILE = '本机mosek.lic文件的完整路径'
```

实验脚本在导入 CVXPY 前调用 `configure_mosek_license()`。它优先采用已有的环境变量；未设置时，依次查找提交目录同级的 `优化求解器MOSEK/mosek.lic` 和用户目录下的 `mosek/mosek.lic`，均未找到时交由 MOSEK 按默认方式查找。

作业文件夹里没有附带个人许可证。如果只是查看已有 CSV 和图片，不需要配置许可证。

## 4. 怎么查看已有结果

```powershell
Import-Csv -LiteralPath './实验/结果/重复计时/20261219_010950_867058/timing_summary.csv' | Format-List
Import-Csv -LiteralPath './实验/结果/实验汇总/20261219_010950_867058/三种步长汇总.csv' | Format-List
Import-Csv -LiteralPath './实验/结果/实验汇总/20261219_010950_867058/bodyfat正则化参数汇总.csv' | Format-List
Get-Content -Encoding UTF8 -LiteralPath './实验/结果/实验汇总/20261219_010950_867058/实验结果核对.md'
```

每次计时的具体记录放在同批次的 `timing_runs.csv` 中。下面是主要与补充实验的四张对比图，点击链接就可以打开：

- [Australian LASSO 三种步长](实验/图表/LASSO/australian/australian_steps_comparison.png)
- [Australian Logistic＋L1 三种步长](实验/图表/Logistic_L1/australian/australian_logistic_steps_comparison.png)
- [Bodyfat 回归补充：LASSO 三种步长](实验/图表/LASSO/bodyfat/bodyfat_steps_comparison.png)
- [Bodyfat 回归补充：三档正则化参数](实验/图表/LASSO/bodyfat/bodyfat_lambda_comparison.png)

正式计时批次固定为 `20261219_010950_867058`，包含9组汇总、45次计时。步长实验每组预运行1次、正式计时5次，时间取中位数。Bodyfat 回归补充参数实验另存单次耗时，不与中位数混用。

结果 CSV 中的“来源”列保留了当时保存文件的路径，只是用来说明结果出处。换电脑后不用照着这个路径找文件，查看和运行时以作业文件夹里的实际位置为准。

## 5. 重新生成图表与中文汇总

如果想根据已有记录重新画图或生成汇总，可以用下面的命令。它们不会重新求解，但会覆盖对应的图片或汇总文件，所以运行前最好先备份需要保留的结果。

```powershell
& $Python './实验/代码/proximal_project/practice/compare_bodyfat_steps.py'
& $Python './实验/代码/proximal_project/practice/compare_australian_steps.py'
& $Python './实验/代码/proximal_project/practice/compare_australian_logistic_steps.py'
& $Python './实验/代码/proximal_project/practice/compare_bodyfat.py'
& $Python './实验/代码/proximal_project/practice/summarize_results.py'
```

绘图脚本读取对应结果目录中的残差历史。三档参数对比中的最小参数曲线使用30000次上限的补充记录。

`summarize_results.py` 使用 `project_paths.py` 的 `REPORT_RUN_ID`，只读取固定计时批次。文件缺失或记录数不符合要求时会报错，不切换批次。它还读取 Bodyfat 回归补充实验的四条单次结果，要求主要与补充实验的四张对比图已存在。固定批次设置不会锁定单次结果文件，重跑单次实验后应留意结果来源。

## 6. 单次实验入口

如果要重新做实验，可以选择下面对应的脚本。它们会重新求解、调用 MOSEK，并保存结果和图片；同名输出会被覆盖，不需要一次运行所有脚本。

| 实验 | 固定步长 | 回溯步长 | 衰减步长 |
| --- | --- | --- | --- |
| Australian LASSO（主要） | `load_australian.py` | `load_australian_backtracking.py` | `load_australian_decay.py` |
| Australian Logistic＋L1（主要） | `load_australian_logistic.py` | `load_australian_logistic_backtracking.py` | `load_australian_logistic_decay.py` |
| Bodyfat LASSO（回归补充） | `load_bodyfat.py` | `load_bodyfat_backtracking.py` | `load_bodyfat_decay.py` |

例如，重新运行 Australian 主要实验的 LASSO 固定步长：

```powershell
& $Python './实验/代码/proximal_project/practice/load_australian.py'
```

Bodyfat 回归补充实验的参数比较均采用固定步长：

| λ / λ_max | 迭代上限 | 脚本 |
| --- | --- | --- |
| 0.1 | 10000 | `load_bodyfat_lambda_0p1.py` |
| 0.01 | 10000 | `load_bodyfat.py` |
| 0.001 | 10000 | `load_bodyfat_lambda_0p001_max10000.py` |
| 0.001 | 30000 | `load_bodyfat_lambda_0p001.py` |

运行其他实验时，把上面示例中的脚本文件名换成表里的对应名称即可。

## 7. 重复计时与批量运行

```powershell
# 重新求解主要及补充实验的九种配置，并创建独立计时批次。
& $Python './实验/代码/proximal_project/practice/repeat_timing.py'

# 重新运行单次实验、绘图、重复计时和中文汇总。
& $Python './实验/代码/proximal_project/practice/refresh_experiments.py'
```

`repeat_timing.py` 每次创建新的时间戳目录，不覆盖原计时批次。`refresh_experiments.py` 会覆盖单次结果和图表，并生成新计时批次；最后的汇总仍读取固定报告批次，不会自动改用新批次。批量运行采用非交互绘图，只保存图片。

主要与补充步长实验均取 `lambda_ratio = 0.01`，从零向量开始，残差容差为 `1e-6`，迭代上限为10000次。计时包含求解器迭代、目标值与残差计算以及内存中的历史记录，不包含数据读取、MOSEK 求解、文件写入和绘图。

## 8. 数值检查与其他文件

```powershell
& $Python './实验/代码/proximal_project/practice/check_logistic_gradient.py'
```

这个脚本读取 Australian 数据，用中心差分检查 Logistic 梯度。它不运行完整的优化实验，也不调用 MOSEK 或保存实验结果。

两个求解器文件是 `lasso_solver.py` 和 `logistic_solver.py`。`soft_threshold.py`、`check_decay.py` 是学习基本算子和步长时保留的小练习，`lasso_basics.py` 则是一个小规模求解例子，会调用 MOSEK 并保存练习图片。单独运行实验脚本时可能弹出图片窗口，关闭窗口后程序才会继续或结束。

## 归档范围

本仓库保留原始实验 Python 代码、Australian 与 Bodyfat 数据、正式批次结果及数值曲线。代码按原文件逐字节复制，未修改，也未重新运行实验或生成结果。

为保护隐私，完整报告、带身份信息的提交压缩包、终端截图、聊天记录、AI 交互记录、历史备份、个人许可证、本机环境及配置不纳入公开归档。原始文件保留在本地。

正式计时及汇总批次为 `20261219_010950_867058`。`ARCHIVE_MANIFEST.json` 记录归档文件的相对路径、字节数和 SHA-256，便于核对文件完整性。该清单不包含自身。


公开归档仅将两份中文汇总 CSV 中的本机绝对来源路径改为项目相对路径；数值字段保持原样，原始 CSV 保留在本地。

早期练习脚本 `lasso_basics.py` 的注释包含本机许可证路径，因此该脚本仅保留在本地，未纳入公开仓库。已有基础练习曲线仍可查看；主要实验及其运行入口不受影响。
