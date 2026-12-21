"""作业 3.1：数组切片、布尔索引、原地缩放和最大值定位。"""
import numpy as np


def main():
    data_matrix = np.arange(100).reshape(10, 10)
    print("原始矩阵", data_matrix.shape)
    print(data_matrix)

    # 行、列下标都取 3、4、5、6。复制一份，保留处理前的中心区域。
    middle = data_matrix[3:7, 3:7].copy()
    print("\n中心 4×4 子矩阵")
    print(middle)

    mask = data_matrix > 75
    data_matrix[mask] = 0
    print(f"\n将大于 75 的 {np.count_nonzero(mask)} 个元素置零，保留 75")

    # 整数数组无法直接用 *= 写回浮点结果，先转换类型，再原地缩放。
    data_matrix = data_matrix.astype(float)
    data_matrix *= 0.8
    print("缩放后的矩阵")
    with np.printoptions(precision=1, floatmode="fixed"):
        print(data_matrix)

    # argmax 默认返回展平后的索引，unravel_index 把它还原成行列坐标。
    max_index = np.argmax(data_matrix)
    max_position = np.unravel_index(max_index, data_matrix.shape)
    max_value = data_matrix[max_position]
    print(f"\n最大值 {max_value:g}，展平索引 {max_index}，行列索引 {tuple(map(int, max_position))}")

    np.testing.assert_array_equal(middle, np.arange(33, 64, 10)[:, None] + np.arange(4))
    np.testing.assert_allclose(data_matrix.ravel()[:76], np.arange(76) * 0.8)
    np.testing.assert_array_equal(data_matrix.ravel()[76:], 0)
    np.testing.assert_array_equal(max_position, (7, 5))
    print("校验通过，75 缩放为 60，76 到 99 均已置零。")


if __name__ == "__main__":
    main()
