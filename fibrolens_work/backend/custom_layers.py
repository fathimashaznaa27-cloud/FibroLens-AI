
"""Custom TensorFlow/Keras layers for FibroLens AI."""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class DropPath(layers.Layer):
    def __init__(self, drop_prob: float = 0.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.drop_prob = float(drop_prob)

    def call(self, x, training=None):
        if self.drop_prob == 0.0 or training is False:
            return x
        if training is None:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        random_tensor = keep_prob + tf.random.uniform(shape, dtype=x.dtype)
        binary_tensor = tf.floor(random_tensor)
        return (x / keep_prob) * binary_tensor

    def get_config(self):
        config = super().get_config()
        config.update({"drop_prob": self.drop_prob})
        return config


class WindowAttention(layers.Layer):
    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int] | int = (7, 7),
        num_heads: int = 4,
        qkv_bias: bool = True,
        dropout_rate: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.dim = int(dim)

        if isinstance(window_size, int):
            self.window_size = (window_size, window_size)
        else:
            self.window_size = (
                int(window_size[0]),
                int(window_size[1]),
            )

        self.num_heads = int(num_heads)
        self.qkv_bias = bool(qkv_bias)
        self.dropout_rate = float(dropout_rate)

        head_dim = self.dim // max(self.num_heads, 1)
        self.scale = head_dim ** -0.5

        self.qkv = layers.Dense(self.dim * 3, use_bias=self.qkv_bias)
        self.attn_drop = layers.Dropout(self.dropout_rate)
        self.proj = layers.Dense(self.dim)
        self.proj_drop = layers.Dropout(self.dropout_rate)

    def build(self, input_shape):
        wh, ww = self.window_size

        self.relative_position_bias_table = self.add_weight(
            name="relative_position_bias_table",
            shape=((2 * wh - 1) * (2 * ww - 1), self.num_heads),
            initializer="zeros",
            trainable=True,
        )

        coords_h = tf.range(wh)
        coords_w = tf.range(ww)

        coords = tf.stack(
            tf.meshgrid(coords_h, coords_w, indexing="ij")
        )

        coords_flat = tf.reshape(coords, [2, -1])
        rel_coords = (
            coords_flat[:, :, None] - coords_flat[:, None, :]
        )

        rel_coords = tf.transpose(rel_coords, [1, 2, 0])

        rel_coords_h = rel_coords[:, :, 0] + (wh - 1)
        rel_coords_w = rel_coords[:, :, 1] + (ww - 1)

        rel_index = (
            rel_coords_h * (2 * ww - 1) + rel_coords_w
        )

        self.relative_position_index = tf.Variable(
            initial_value=tf.reshape(rel_index, [-1]),
            trainable=False,
            dtype=tf.int32,
            name="relative_position_index",
        )

        super().build(input_shape)

    def call(self, x, mask=None, training=None):
        rank = x.shape.rank

        # Handle rank-4 feature maps: [B, H, W, C]
        if rank == 4:
            batch = tf.shape(x)[0]
            height = tf.shape(x)[1]
            width = tf.shape(x)[2]
            channels = tf.shape(x)[3]

            wh, ww = self.window_size

            pad_h = (wh - height % wh) % wh
            pad_w = (ww - width % ww) % ww

            x_padded = tf.pad(
                x,
                [[0, 0], [0, pad_h], [0, pad_w], [0, 0]],
            )

            padded_h = height + pad_h
            padded_w = width + pad_w

            x_windows = tf.reshape(
                x_padded,
                [
                    batch,
                    padded_h // wh,
                    wh,
                    padded_w // ww,
                    ww,
                    channels,
                ],
            )

            x_windows = tf.transpose(
                x_windows, [0, 1, 3, 2, 4, 5]
            )

            x_windows = tf.reshape(
                x_windows, [-1, wh * ww, channels]
            )

            restore_shape = (
                batch, padded_h, padded_w, channels
            )

        # Also support already-flattened window tokens.
        elif rank == 3:
            x_windows = x
            restore_shape = None

        else:
            raise ValueError(
                "WindowAttention expects rank-3 or rank-4 input."
            )

        shape = tf.shape(x_windows)

        b_win = shape[0]
        n_tokens = shape[1]
        channels = shape[2]

        qkv = self.qkv(x_windows)

        qkv = tf.reshape(
            qkv,
            [
                b_win,
                n_tokens,
                3,
                self.num_heads,
                channels // self.num_heads,
            ],
        )

        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])

        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale

        attn = tf.matmul(q, k, transpose_b=True)

        bias = tf.gather(
            self.relative_position_bias_table,
            self.relative_position_index,
        )

        bias = tf.reshape(
            bias, [n_tokens, n_tokens, self.num_heads]
        )

        bias = tf.transpose(bias, [2, 0, 1])

        attn = attn + tf.expand_dims(bias, 0)

        if mask is not None:
            num_win = tf.shape(mask)[0]

            attn = tf.reshape(
                attn,
                [
                    b_win // num_win,
                    num_win,
                    self.num_heads,
                    n_tokens,
                    n_tokens,
                ],
            )

            attn = attn + tf.expand_dims(
                tf.expand_dims(mask, 1), 0
            )

            attn = tf.reshape(
                attn,
                [-1, self.num_heads, n_tokens, n_tokens],
            )

        attn = tf.nn.softmax(attn, axis=-1)

        attn = self.attn_drop(
            attn, training=training
        )

        out = tf.matmul(attn, v)

        out = tf.transpose(out, [0, 2, 1, 3])

        out = tf.reshape(
            out, [b_win, n_tokens, channels]
        )

        out = self.proj(out)

        out = self.proj_drop(
            out, training=training
        )

        # Reconstruct original feature map.
        if rank == 4:
            wh, ww = self.window_size

            batch, padded_h, padded_w, channels = restore_shape

            out = tf.reshape(
                out,
                [
                    batch,
                    padded_h // wh,
                    padded_w // ww,
                    wh,
                    ww,
                    channels,
                ],
            )

            out = tf.transpose(
                out, [0, 1, 3, 2, 4, 5]
            )

            out = tf.reshape(
                out,
                [batch, padded_h, padded_w, channels],
            )

            out = out[:, :height, :width, :]

        return out

    def get_config(self):
        config = super().get_config()

        config.update({
            "dim": self.dim,
            "window_size": self.window_size,
            "num_heads": self.num_heads,
            "qkv_bias": self.qkv_bias,
            "dropout_rate": self.dropout_rate,
        })

        return config


class SwinTransformerBlock(layers.Layer):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.mlp_ratio = float(mlp_ratio)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path_rate)

        self.norm1 = layers.LayerNormalization(epsilon=1e-5)

        self.attn = WindowAttention(
            dim=self.dim,
            window_size=(
                self.window_size,
                self.window_size,
            ),
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
        )

        self.drop_path = DropPath(self.drop_path_rate)

        self.norm2 = layers.LayerNormalization(epsilon=1e-5)

        hidden_dim = int(self.dim * self.mlp_ratio)

        self.mlp = keras.Sequential([
            layers.Dense(hidden_dim, activation="gelu"),
            layers.Dropout(self.dropout_rate),
            layers.Dense(self.dim),
            layers.Dropout(self.dropout_rate),
        ])

    def call(self, x, training=None):
        if len(x.shape) == 4:
            shape = tf.shape(x)

            b, h, w, c = (
                shape[0], shape[1], shape[2], shape[3]
            )

            shortcut = x

            x_norm = self.norm1(x)

            ws = self.window_size

            pad_b = (ws - h % ws) % ws
            pad_r = (ws - w % ws) % ws

            x_pad = tf.pad(
                x_norm,
                [[0, 0], [0, pad_b], [0, pad_r], [0, 0]],
            )

            hp = h + pad_b
            wp = w + pad_r

            if self.shift_size > 0:
                x_shift = tf.roll(
                    x_pad,
                    shift=[
                        -self.shift_size,
                        -self.shift_size,
                    ],
                    axis=[1, 2],
                )
            else:
                x_shift = x_pad

            windows = tf.reshape(
                x_shift,
                [
                    b,
                    hp // ws,
                    ws,
                    wp // ws,
                    ws,
                    c,
                ],
            )

            windows = tf.transpose(
                windows, [0, 1, 3, 2, 4, 5]
            )

            windows = tf.reshape(
                windows, [-1, ws * ws, c]
            )

            attn_windows = self.attn(
                windows, training=training
            )

            attn_windows = tf.reshape(
                attn_windows,
                [
                    b,
                    hp // ws,
                    wp // ws,
                    ws,
                    ws,
                    c,
                ],
            )

            attn_windows = tf.transpose(
                attn_windows, [0, 1, 3, 2, 4, 5]
            )

            x_merged = tf.reshape(
                attn_windows, [b, hp, wp, c]
            )

            if self.shift_size > 0:
                x_merged = tf.roll(
                    x_merged,
                    shift=[
                        self.shift_size,
                        self.shift_size,
                    ],
                    axis=[1, 2],
                )

            x_unpad = x_merged[:, :h, :w, :]

            x = shortcut + self.drop_path(
                x_unpad, training=training
            )

            x = x + self.drop_path(
                self.mlp(
                    self.norm2(x), training=training
                ),
                training=training,
            )

            return x

        shortcut = x

        x = shortcut + self.drop_path(
            self.attn(
                self.norm1(x), training=training
            ),
            training=training,
        )

        return x + self.drop_path(
            self.mlp(
                self.norm2(x), training=training
            ),
            training=training,
        )

    def get_config(self):
        config = super().get_config()

        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "shift_size": self.shift_size,
            "mlp_ratio": self.mlp_ratio,
            "dropout_rate": self.dropout_rate,
            "drop_path_rate": self.drop_path_rate,
        })

        return config


class PatchEmbed(layers.Layer):
    def __init__(
        self,
        patch_size: int = 4,
        embed_dim: int = 96,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)

        self.proj = layers.Conv2D(
            self.embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
        )

        self.norm = layers.LayerNormalization(
            epsilon=1e-5
        )

    def call(self, x):
        return self.norm(self.proj(x))

    def get_config(self):
        config = super().get_config()

        config.update({
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
        })

        return config


class PatchMerging(layers.Layer):
    def __init__(self, dim: int, **kwargs: Any):
        super().__init__(**kwargs)

        self.dim = int(dim)

        self.reduction = layers.Dense(
            2 * self.dim, use_bias=False
        )

        self.norm = layers.LayerNormalization(
            epsilon=1e-5
        )

    def call(self, x):
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        merged = tf.concat(
            [x0, x1, x2, x3], axis=-1
        )

        return self.reduction(self.norm(merged))

    def get_config(self):
        config = super().get_config()
        config.update({"dim": self.dim})
        return config


class AttentionGate(layers.Layer):
    def __init__(self, filters: int, **kwargs: Any):
        super().__init__(**kwargs)

        self.filters = int(filters)

        self.wg = layers.Conv2D(
            self.filters, kernel_size=1, padding="same"
        )

        self.wx = layers.Conv2D(
            self.filters, kernel_size=1, padding="same"
        )

        self.psi = layers.Conv2D(
            1,
            kernel_size=1,
            padding="same",
            activation="sigmoid",
        )

    def call(self, inputs):
        x, g = inputs

        g1 = self.wg(g)
        x1 = self.wx(x)

        act = tf.nn.relu(g1 + x1)

        alpha = self.psi(act)

        return x * alpha

    def get_config(self):
        config = super().get_config()
        config.update({"filters": self.filters})
        return config


def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(
        tf.cast(y_true, tf.float32), [-1]
    )

    y_pred_f = tf.reshape(
        tf.cast(y_pred, tf.float32), [-1]
    )

    intersection = tf.reduce_sum(
        y_true_f * y_pred_f
    )

    return 1.0 - (
        (2.0 * intersection + smooth)
        /
        (
            tf.reduce_sum(y_true_f)
            + tf.reduce_sum(y_pred_f)
            + smooth
        )
    )


def get_custom_objects():
    return {
        "DropPath": DropPath,
        "StochasticDepth": DropPath,
        "WindowAttention": WindowAttention,
        "SwinTransformerBlock": SwinTransformerBlock,
        "SwinBlock": SwinTransformerBlock,
        "PatchEmbed": PatchEmbed,
        "PatchEmbedding": PatchEmbed,
        "PatchMerging": PatchMerging,
        "AttentionGate": AttentionGate,
        "dice_loss": dice_loss,
    }
