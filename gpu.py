import pandas as pd
import matplotlib.pyplot as plt

# 设置中文字体，避免乱码
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题


# 读取 Excel
file_path = "D:\BeeDetection\experiment_results_noisy.xlsx"  # 你的文件路径
df = pd.read_excel(file_path)

# 确保 epoch 是整数
df["epoch"] = df["epoch"].astype(int)

# 想要展示的指标
metrics = ["mAP50(B)", "mAP50-95(B)", "train/box_loss", "val/box_loss"]

# 绘图
for metric in metrics:
    plt.figure(figsize=(8, 5))

    for method in df["method"].unique():
        df_method = df[df["method"] == method]
        plt.plot(df_method["epoch"], df_method[metric], marker="o", label=method)

    plt.title(f"{metric} 对比曲线")
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.legend()
    plt.grid(True)
    plt.show()
