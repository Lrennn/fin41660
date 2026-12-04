import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from core import config
from core.data import load_data

# 1. Tải dữ liệu và xác định điểm chia 75% Estimation Window
data = load_data()
n_est = config.n_estimation(len(data))
est = data.iloc[:n_est]
split_date = data.index[n_est]

config.OUTPUTS.mkdir(exist_ok=True)

# Tìm đúng tên cột tỷ giá gốc trong dataset (thường là 'price' hoặc 's' hoặc 'DEXJPUS')
price_col = next((c for c in ["price", "s", "spot", "DEXJPUS"] if c in data.columns), data.columns[0])

# --- HÌNH GỘP 3 PANEL (Dùng làm Figure 1 chuẩn học thuật) ---
fig, axes = plt.subplots(3, 1, figsize=(10, 9))

# Panel A: Spot Price Level
axes[0].plot(data.index, data[price_col], color="#1f4e78", lw=1.0)
axes[0].axvline(split_date, color="#c00000", ls="--", lw=1.2, label="Estimation / Evaluation Split (2020-02-28)")
axes[0].set_title("Panel A: USD/JPY Spot Exchange Rate Level", fontweight="bold")
axes[0].set_ylabel("JPY per USD")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.25)

# Panel B: Daily Log Returns (%)
axes[1].plot(data.index, data["r"], color="#2e75b6", lw=0.7)
axes[1].axvline(split_date, color="#c00000", ls="--", lw=1.2)
axes[1].axhline(0, color="black", lw=0.6, alpha=0.6)
axes[1].set_title("Panel B: Daily Log Returns (%)", fontweight="bold")
axes[1].set_ylabel("Return (%)")
axes[1].grid(alpha=0.25)

# Panel C: ACF of Squared Returns (trên Estimation Window)
plot_acf(est["r"] ** 2, lags=20, ax=axes[2], color="#1f4e78", vlines_kwargs={"colors": "#1f4e78"})
axes[2].set_title("Panel C: Autocorrelation Function (ACF) of Squared Returns (Estimation Window)", fontweight="bold")
axes[2].set_xlabel("Lag (Days)")
axes[2].set_ylabel("Autocorrelation")
axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(config.OUTPUTS / "fig2_4_combined.png", dpi=300)
plt.close()

# --- XUẤT THÊM 3 FILE ẢNH RỜI (Nếu bạn muốn chèn từng hình riêng lẻ) ---
# 1. Price plot
plt.figure(figsize=(9, 3.5))
plt.plot(data.index, data[price_col], color="#1f4e78", lw=1.0)
plt.axvline(split_date, color="#c00000", ls="--", lw=1.2, label="Est/Eval Split (2020-02-28)")
plt.title("USD/JPY Spot Exchange Rate (Level)", fontweight="bold")
plt.ylabel("JPY per USD")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(config.OUTPUTS / "fig2_4a_price.png", dpi=300)
plt.close()

# 2. Return plot
plt.figure(figsize=(9, 3.5))
plt.plot(data.index, data["r"], color="#2e75b6", lw=0.7)
plt.axvline(split_date, color="#c00000", ls="--", lw=1.2, label="Est/Eval Split (2020-02-28)")
plt.title("USD/JPY Daily Log Returns (%)", fontweight="bold")
plt.ylabel("Return (%)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(config.OUTPUTS / "fig2_4b_returns.png", dpi=300)
plt.close()

# 3. ACF of squared returns
fig, ax = plt.subplots(figsize=(9, 3.5))
plot_acf(est["r"] ** 2, lags=20, ax=ax, color="#1f4e78", vlines_kwargs={"colors": "#1f4e78"})
ax.set_title("ACF of Squared Daily Returns (Estimation Window)", fontweight="bold")
ax.set_xlabel("Lag (Days)")
ax.set_ylabel("Autocorrelation")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(config.OUTPUTS / "fig2_4c_acf_sq_returns.png", dpi=300)
plt.close()
print("Done! Saved all 4 PNG figures to outputs/.")