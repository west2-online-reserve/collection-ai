"""作业 3.2：用广播计算两组点的欧几里得距离。"""
import argparse

import numpy as np


def calculate_distances(points_A, points_B):
    # (5, 1, 2) 与 (1, 8, 2) 相减得到 (5, 8, 2)，最后一维是横纵坐标差。
    subtraction = points_A[:, np.newaxis, :] - points_B[np.newaxis, :, :]
    distance_matrix = np.sqrt(np.sum(subtraction ** 2, axis=2))

    # 每行对应一个 A 点。沿列取最小值，每个 A 点保留一个距离。
    min_distance = distance_matrix.min(axis=1)

    # 每列对应一个 B 点。该列只要有一个距离严格小于 20，就选中这个 B 点。
    close_mask = np.any(distance_matrix < 20, axis=0)
    close_indices = np.where(close_mask)[0]
    return distance_matrix, min_distance, close_indices


def main(seed=None):
    if seed is not None:
        np.random.seed(seed)
        print(f"随机种子 {seed}")
    # randint 不含上界，所以写 101 才能取到 100。
    points_A = np.random.randint(0, 101, size=(5, 2))
    points_B = np.random.randint(0, 101, size=(8, 2))
    distance_matrix, min_distance, close_indices = calculate_distances(points_A, points_B)

    print("A 组坐标（对应行）")
    print(points_A)
    print("B 组坐标（对应列）")
    print(points_B)
    with np.printoptions(precision=2, floatmode="fixed", linewidth=90):
        print(f"\n距离矩阵 {distance_matrix.shape}，仅显示时保留两位小数")
        print(distance_matrix)
        print("每个 A 点到最近 B 点的距离")
        print(min_distance)
    print("与至少一个 A 点距离小于 20 的 B 点索引（从 0 开始）")
    print(close_indices if close_indices.size else "没有符合条件的点")

    # 另用横纵坐标和 hypot 复算，检查轴的方向以及严格小于 20 的边界。
    dx = points_A[:, 0, None] - points_B[:, 0]
    dy = points_A[:, 1, None] - points_B[:, 1]
    expected = np.hypot(dx, dy)
    np.testing.assert_allclose(distance_matrix, expected)
    np.testing.assert_allclose(min_distance, expected.min(axis=1))
    np.testing.assert_array_equal(close_indices, np.flatnonzero(expected.min(axis=0) < 20))
    print("校验通过，40 个距离、5 个最小值和 B 点索引均一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="可选，指定随机种子以复现同一组坐标")
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("随机种子应为 0 至 4294967295 之间的整数")
    main(args.seed)
