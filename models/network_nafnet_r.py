import torch
import torch.nn as nn


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        _, c, _, _ = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, c, 1, 1) * y + bias.view(1, c, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps
        y, var, weight = ctx.saved_tensors
        g = grad_output * weight.view(1, -1, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1.0 / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return (
            gx,
            (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0),
            grad_output.sum(dim=3).sum(dim=2).sum(dim=0),
            None,
        )


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class RMSNorm2d(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-3, keepdim=True) + self.eps)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


def _check_group_pw(in_channels, out_channels, group_pw, layer_name):
    if group_pw < 1:
        raise ValueError(f"group_pw={group_pw} 不合法，必须 >= 1")
    if in_channels % group_pw != 0 or out_channels % group_pw != 0:
        raise ValueError(
            f"{layer_name} 使用 group_pw={group_pw} 时要求输入/输出通道都能整除，"
            f"但收到 in_channels={in_channels}, out_channels={out_channels}"
        )


def _make_pointwise_projection(in_channels, out_channels, group_pw, use_low, low_rank, layer_name):
    if not use_low:
        return nn.Conv2d(in_channels, out_channels, kernel_size=1, groups=group_pw, bias=True)

    if low_rank is None:
        raise ValueError(f"{layer_name} 启用 use_low=True 时必须提供 low_rank")
    if not isinstance(low_rank, int) or low_rank <= 0:
        raise ValueError(f"{layer_name} 的 low_rank={low_rank} 不合法，必须是正整数")
    if low_rank >= min(in_channels, out_channels):
        raise ValueError(
            f"{layer_name} 的 low_rank={low_rank} 必须小于 min(in_channels, out_channels)="
            f"{min(in_channels, out_channels)}"
        )
    _check_group_pw(in_channels, low_rank, group_pw, f'{layer_name}.low_in')
    _check_group_pw(low_rank, out_channels, group_pw, f'{layer_name}.low_out')

    return nn.Sequential(
        nn.Conv2d(in_channels, low_rank, kernel_size=1, groups=group_pw, bias=True),
        nn.Conv2d(low_rank, out_channels, kernel_size=1, groups=group_pw, bias=True),
    )


class SpatialBlock(nn.Module):
    def __init__(
        self,
        c,
        DW_Expand=2,
        drop_out_rate=0.0,
        n_dw3=None,
        dw_pattern=None,
        dwconv_type='default',
        dw_dilation=1,
        group_pw=1,
        use_low=False,
        low_rank=None,
    ):
        super().__init__()
        dw_channel = c * DW_Expand

        if n_dw3 is None:
            n_dw3 = dw_channel
        if dwconv_type not in ('default', 'asym', 'asym_serial'):
            raise ValueError(f"dwconv_type='{dwconv_type}' 不合法，请选择 'default' | 'asym'")
        if dw_dilation < 1:
            raise ValueError(f"dw_dilation={dw_dilation} 不合法，必须 >= 1")

        self.n_dw3 = n_dw3
        self.n_1x1 = dw_channel - n_dw3
        self.dw_channel = dw_channel
        self.dwconv_type = dwconv_type
        self.dw_dilation = dw_dilation
        self.group_pw = group_pw
        self.use_low = use_low
        self.low_rank = low_rank

        _check_group_pw(dw_channel // 2, c, group_pw, 'SpatialBlock.conv3')

        self.conv1 = _make_pointwise_projection(
            c,
            dw_channel,
            1,
            use_low,
            low_rank,
            'SpatialBlock.conv1',
        )

        if self.n_dw3 > 0:
            if self.dwconv_type == 'default':
                self.conv2_3x3 = nn.Conv2d(
                    self.n_dw3,
                    self.n_dw3,
                    kernel_size=3,
                    padding=self.dw_dilation,
                    dilation=self.dw_dilation,
                    groups=self.n_dw3,
                    bias=True,
                )
            else:
                # Non-symmetric branch keeps the current 1x3 -> 3x1 design and does not use dw_dilation.
                self.conv2_1x3 = nn.Conv2d(
                    self.n_dw3,
                    self.n_dw3,
                    kernel_size=(1, 3),
                    padding=(0, 1),
                    groups=self.n_dw3,
                    bias=True,
                )
                self.conv2_3x1 = nn.Conv2d(
                    self.n_dw3,
                    self.n_dw3,
                    kernel_size=(3, 1),
                    padding=(1, 0),
                    groups=self.n_dw3,
                    bias=True,
                )
        if self.n_1x1 > 0:
            self.conv2_1x1 = nn.Conv2d(
                self.n_1x1,
                self.n_1x1,
                kernel_size=1,
                groups=self.n_1x1,
                bias=True,
            )

        if dw_pattern is None:
            dw_pattern = '3_1'
        self.dw_pattern = dw_pattern

        self.register_buffer(
            'channel_order',
            self._build_channel_order(dw_pattern, n_dw3, self.n_1x1, dw_channel),
        )
        self.register_buffer('channel_restore', torch.argsort(self.channel_order))

        self.conv3 = nn.Conv2d(
            dw_channel // 2,
            c,
            kernel_size=1,
            groups=group_pw,
            bias=True,
        )
        self.sg = SimpleGate()
        self.norm1 = LayerNorm2d(c)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))

    @staticmethod
    def _build_channel_order(pattern, n_dw3, n_1x1, dw_channel):
        if pattern == '3_1':
            idx_3x3 = list(range(0, n_dw3))
            idx_1x1 = list(range(n_dw3, dw_channel))
        elif pattern == '1_3':
            idx_1x1 = list(range(0, n_1x1))
            idx_3x3 = list(range(n_1x1, dw_channel))
        elif pattern == '3131':
            seg_3 = n_dw3 // 2
            seg_1 = n_1x1 // 2
            idx_3x3 = list(range(0, seg_3)) + list(range(seg_3 + seg_1, seg_3 * 2 + seg_1))
            idx_1x1 = list(range(seg_3, seg_3 + seg_1)) + list(range(seg_3 * 2 + seg_1, dw_channel))
        elif pattern == '3113':
            seg_3 = n_dw3 // 2
            idx_3x3 = list(range(0, seg_3)) + list(range(seg_3 + n_1x1, dw_channel))
            idx_1x1 = list(range(seg_3, seg_3 + n_1x1))
        else:
            raise ValueError(f"dw_pattern='{pattern}' 不合法，请选择 '3_1' | '1_3' | '3131' | '3113'")
        return torch.tensor(idx_3x3 + idx_1x1, dtype=torch.long)

    def _apply_3x3_branch(self, x):
        if self.dwconv_type == 'default':
            return self.conv2_3x3(x)
        return self.conv2_3x1(self.conv2_1x3(x))

    def forward_res(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)

        if self.n_dw3 == self.dw_channel:
            x = self._apply_3x3_branch(x)
        elif self.n_dw3 == 0:
            x = self.conv2_1x1(x)
        else:
            x = x[:, self.channel_order, :, :]
            x_3x3 = self._apply_3x3_branch(x[:, :self.n_dw3, :, :])
            x_1x1 = self.conv2_1x1(x[:, self.n_dw3:, :, :])
            x = torch.cat([x_3x3, x_1x1], dim=1)
            x = x[:, self.channel_restore, :, :]

        x = self.sg(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        return x * self.beta

    def forward(self, inp):
        return inp + self.forward_res(inp)


class ChannelBlock(nn.Module):
    def __init__(self, c, FFN_Expand=2, drop_out_rate=0.0, group_pw=1, use_low=False, low_rank=None):
        super().__init__()
        ffn_channel = FFN_Expand * c
        _check_group_pw(ffn_channel // 2, c, group_pw, 'ChannelBlock.conv5')
        self.group_pw = group_pw
        self.use_low = use_low
        self.low_rank = low_rank
        self.conv4 = _make_pointwise_projection(
            c,
            ffn_channel,
            1,
            use_low,
            low_rank,
            'ChannelBlock.conv4',
        )
        self.conv5 = nn.Conv2d(
            ffn_channel // 2,
            c,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=group_pw,
            bias=True,
        )
        self.sg = SimpleGate()
        self.norm2 = LayerNorm2d(c)
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1), requires_grad=True)

    def forward_res(self, inp):
        x = self.norm2(inp)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return x * self.gamma

    def forward(self, inp):
        return inp + self.forward_res(inp)


def build_body(nc, nb_s, nb_c, mode, DW_Expand, FFN_Expand, drop_out_rate, n_dw3, dw_pattern, dwconv_type, dw_dilation, group_pw, use_low, low_rank):
    S = lambda: SpatialBlock(nc, DW_Expand, drop_out_rate, n_dw3, dw_pattern, dwconv_type, dw_dilation, group_pw, use_low, low_rank)
    C = lambda: ChannelBlock(nc, FFN_Expand, drop_out_rate, group_pw, use_low, low_rank)

    if mode == 'S_C':
        return [S() for _ in range(nb_s)] + [C() for _ in range(nb_c)]
    if mode == 'C_S':
        return [C() for _ in range(nb_c)] + [S() for _ in range(nb_s)]
    if mode == 'SC':
        blocks = []
        for _ in range(nb_s):
            blocks += [S(), C()]
        return blocks
    if mode == 'CS':
        blocks = []
        for _ in range(nb_c):
            blocks += [C(), S()]
        return blocks
    if mode == 'S2C2':
        if nb_s != nb_c:
            raise ValueError(f"mode='{mode}' 要求 nb_s == nb_c, 但收到 nb_s={nb_s}, nb_c={nb_c}")
        if nb_s % 2 != 0 or nb_c % 2 != 0:
            raise ValueError(f"mode='{mode}' 要求 nb_s 和 nb_c 都能被 2 整除, 但收到 nb_s={nb_s}, nb_c={nb_c}")
        blocks = []
        for _ in range(nb_s // 2):
            blocks += [S(), S(), C(), C()]
        return blocks
    if mode == 'S4C4':
        if nb_s != nb_c:
            raise ValueError(f"mode='{mode}' 要求 nb_s == nb_c, 但收到 nb_s={nb_s}, nb_c={nb_c}")
        if nb_s % 4 != 0 or nb_c % 4 != 0:
            raise ValueError(f"mode='{mode}' 要求 nb_s 和 nb_c 都能被 4 整除, 但收到 nb_s={nb_s}, nb_c={nb_c}")
        blocks = []
        for _ in range(nb_s // 4):
            blocks += [S(), S(), S(), S(), C(), C(), C(), C()]
        return blocks
    raise ValueError(f"mode='{mode}' 不合法，请选择 'S_C' | 'C_S' | 'SC' | 'CS' | 'S2C2' | 'S4C4'")


class NAFNet(nn.Module):
    def __init__(
        self,
        in_nc=1,
        out_nc=1,
        nc=64,
        nb_s=20,
        nb_c=20,
        mode='SC',
        DW_Expand=2,
        FFN_Expand=2,
        drop_out_rate=0.0,
        n_dw3=None,
        dw_pattern=None,
        dwconv_type='default',
        dw_dilation=1,
        group_pw=1,
        use_low=False,
        low_rank=None,
        res_size=8,
    ):
        super().__init__()
        self.mode = mode
        self.res_size = res_size
        self.register_buffer('res_size', torch.tensor(res_size))

        self.head = nn.Conv2d(in_nc, nc, 1, 1, 0)
        blocks = build_body(nc, nb_s, nb_c, mode, DW_Expand, FFN_Expand, drop_out_rate, n_dw3, dw_pattern, dwconv_type, dw_dilation, group_pw, use_low, low_rank)
        self.body = nn.ModuleList(blocks)
        num_layers = len(self.body)

        self.attn_queries = nn.Parameter(torch.zeros(num_layers, nc))
        self.attn_norm = RMSNorm2d()
        self.tail = nn.Conv2d(nc, out_nc, 1, 1, 0)

    def block_attn_res(self, blocks, partial_block, query):
        if partial_block is not None:
            value = torch.stack(blocks + [partial_block], dim=0)
        else:
            value = torch.stack(blocks, dim=0)

        key = self.attn_norm(value)
        logits = torch.einsum('c, nbc... -> nb...', query, key)
        weights = logits.softmax(dim=0)
        return torch.einsum('nb..., nbc... -> bc...', weights, value)

    def forward(self, x):
        x = self.head(x)
        blocks_history = [x]
        partial_block = None

        for i, layer in enumerate(self.body):
            query = self.attn_queries[i]
            h_l = self.block_attn_res(blocks_history, partial_block, query)
            res_out = layer.forward_res(h_l)

            if partial_block is None:
                partial_block = res_out
            else:
                partial_block = partial_block + res_out

            if (i + 1) % self.res_size == 0:
                blocks_history.append(partial_block)
                partial_block = None

        if partial_block is not None:
            blocks_history.append(partial_block)

        out = sum(blocks_history)
        return self.tail(out)
