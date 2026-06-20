import torch

ckpt = torch.load('/home/neogu/KAIR/denoising/nafnet25_s_c_no_1_3_new/models/5000_G.pth', map_location='cpu')

state_dict = ckpt  # ← 直接用，不需要取子key

order_keys = [k for k in state_dict if k.endswith('channel_order')]
print("找到的 channel_order keys:", order_keys)

# 取第一个 block 看一下（所有 block 的 pattern 应该一样）
key = order_keys[0]
order = state_dict[key]
order_list = order.tolist()
n = len(order)
half = n // 2

first_half = order_list[:half]

if first_half == list(range(half)):
    # 前半段是 [0,1,2,...,half-1]，完全连续 → 3_1
    print("→ dw_pattern = '3_1'")
elif first_half == list(range(half, n)):
    # 前半段是 [half, half+1,...,n-1] → 1_3
    print("→ dw_pattern = '1_3'")
else:
    # 前半段不连续，有跳跃 → 3131
    print("→ dw_pattern = '3131'")
    # 进一步验证：检查是否符合交替分段结构
    seg_3 = order_list[0]  # 第一段3x3起点应该是0，这里看第一个跳跃点
    jump = next(i for i in range(1, half) if order_list[i] != order_list[i-1] + 1)
    print(f"  第一段3×3长度(seg_3): {jump}")