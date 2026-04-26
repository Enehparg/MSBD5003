import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import *
from pyspark.ml.linalg import Vectors, VectorUDT
import numpy as np
from sklearn.cluster import DBSCAN
from pyspark.sql.functions import udf

def get_x(vec):
    return float(vec[0])

def get_y(vec):
    return float(vec[1])

udf_get_x = udf(get_x, DoubleType())
udf_get_y = udf(get_y, DoubleType())

def run_dbscan_partition_with_boundary(partition_id, iterator, all_data, eps, min_samples):
    """
    在扩展分区上运行 DBSCAN（关键改进：加载相邻分区数据）
    这样跨分区的簇能被正确识别
    """
    rows = list(iterator)
    if len(rows) == 0:
        return iter([])
    
    # 获取当前分区的原始点
    current_ids = {row.id for row in rows}
    current_coords = {row.id: (row.x, row.y) for row in rows}
    
    # 获取所有点
    all_coords = {row.id: (row.x, row.y) for row in all_data}
    
    # 为当前分区扩展数据：找出距离≤eps的其他分区的点
    extended_rows = []
    extended_ids = []
    extended_coords_list = []
    is_original_flags = []
    
    # 1. 添加当前分区的原始点
    for row in rows:
        extended_rows.append(row)
        extended_ids.append(row.id)
        extended_coords_list.append([row.x, row.y])
        is_original_flags.append(True)
    
    # 2. 添加边界点（来自其他分区但距离≤eps的点）
    for other_id, (other_x, other_y) in all_coords.items():
        if other_id not in current_ids:
            # 检查是否有点在当前分区且距离≤eps
            is_neighbor = False
            for curr_x, curr_y in current_coords.values():
                dist = np.sqrt((other_x - curr_x)**2 + (other_y - curr_y)**2)
                if dist <= eps:
                    is_neighbor = True
                    break
            
            if is_neighbor:
                extended_ids.append(other_id)
                extended_coords_list.append([other_x, other_y])
                is_original_flags.append(False)
    
    # 3. 在扩展的点集上运行DBSCAN
    if extended_coords_list:
        coords = np.array(extended_coords_list)
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(coords)
        
        # 4. 只返回原始分区的点，但使用扩展DBSCAN的标签
        # 使用全局唯一的簇ID：partition_id * 1000 + local_cluster_id
        for i, id_val in enumerate(extended_ids):
            if is_original_flags[i]:  # 只返回原始分区的点
                local_cluster_id = int(labels[i])
                # 为每个分区的簇创建唯一ID
                if local_cluster_id == -1:
                    global_cluster_id = -1  # 噪声保持-1
                else:
                    global_cluster_id = partition_id * 1000 + local_cluster_id
                yield (id_val, global_cluster_id)


def merge_crossing_clusters_with_debug(cluster_df, df_coords, all_data, eps):
    """
    合并跨分区边界的簇（改进版）
    使用全局簇ID，只合并通过边界直接连接的簇
    """
    clusters = cluster_df.collect()
    coords_dict = {}
    
    for row in df_coords.collect():
        coords_dict[row.id] = (row.x, row.y)
    
    # 初始化：每个点的全局簇ID
    cluster_map = {}  # id -> global_cluster_id
    for cluster_result in clusters:
        cluster_map[cluster_result.id] = cluster_result.cluster
    
    print(f"初始全局簇分布: {cluster_map}")
    unique_clusters = set(v for v in cluster_map.values() if v != -1)
    print(f"初始簇数量（非噪声）: {len(unique_clusters)}")
    print(f"初始簇ID列表: {sorted(unique_clusters)}")
    
    # 构建Union-Find数据结构（用于全局簇ID）
    parent = {}
    for cid in unique_clusters:
        parent[cid] = cid
    
    def find(x):
        if x not in parent:
            return x
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
            print(f"  合并全局簇 {px} 和 {py}")
    
    # 检查所有点对，找到跨分区相邻的点
    point_ids = list(cluster_map.keys())
    merged_cluster_pairs = set()
    
    print(f"\n检查点对连接性（eps={eps})...")
    for i in range(len(point_ids)):
        for j in range(i + 1, len(point_ids)):
            id_i, id_j = point_ids[i], point_ids[j]
            x_i, y_i = coords_dict[id_i]
            x_j, y_j = coords_dict[id_j]
            
            dist = np.sqrt((x_i - x_j)**2 + (y_i - y_j)**2)
            cluster_i = cluster_map[id_i]
            cluster_j = cluster_map[id_j]
            
            # 如果距离≤eps且来自不同的簇且都非噪声
            if dist <= eps and cluster_i != cluster_j and cluster_i != -1 and cluster_j != -1:
                pair_key = (min(cluster_i, cluster_j), max(cluster_i, cluster_j))
                if pair_key not in merged_cluster_pairs:
                    print(f"  点{id_i}({x_i:.2f},{y_i:.2f}) 簇{cluster_i} ←→ 点{id_j}({x_j:.2f},{y_j:.2f}) 簇{cluster_j}, 距离={dist:.3f}")
                    union(cluster_i, cluster_j)
                    merged_cluster_pairs.add(pair_key)
    
    # 重新映射簇ID
    new_cluster_map = {}
    cluster_remap = {}  # 旧簇ID -> 新簇ID
    next_cluster_id = 0
    
    for id_val, old_cluster in cluster_map.items():
        if old_cluster == -1:
            new_cluster_map[id_val] = -1
        else:
            root = find(old_cluster)
            if root not in cluster_remap:
                cluster_remap[root] = next_cluster_id
                next_cluster_id += 1
            new_cluster_map[id_val] = cluster_remap[root]
    
    print(f"\n最终簇数量: {next_cluster_id}")
    print(f"最终簇分布: {new_cluster_map}")
    
    return new_cluster_map

def main():
    # 1. 创建 SparkSession（连接集群）
    spark = SparkSession.builder \
        .appName("DBSCAN_Clustering") \
        .master("spark://127.0.1.1:7077") \
        .config("spark.executor.memory", "1g") \
        .config("spark.executor.cores", "2") \
        .config("spark.sql.shuffle.partitions", "9") \
        .config("spark.default.parallelism", "9") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    # 设置检查点目录（用于容错）
    spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoint")
    
    print(f"Spark 应用 ID: {spark.sparkContext.applicationId}")
    print(f"Spark Master: {spark.sparkContext.master}")
    
    # 2. 参数设置（针对moons数据集优化）
    EPS = 0.15  # moons数据集：0.15-0.2效果最好
    MIN_SAMPLES = 3  # 提高到3确保更好的聚类质量
    GRID_SIZE = EPS * 3  # 调整网格大小
    
    # 广播参数到所有 Executor
    global bc_eps, bc_min_samples
    bc_eps = spark.sparkContext.broadcast(EPS)
    bc_min_samples = spark.sparkContext.broadcast(MIN_SAMPLES)
    
    # 3. 准备数据（从CSV文件读取）
    csv_file_path = "moons.csv"  # 改为你的CSV文件路径
    
    # 读取CSV文件
    df_csv = spark.read.csv(csv_file_path, header=True, inferSchema=True)
    
    # 添加ID列并创建特征向量
    def make_vector(x1, x2):
        return Vectors.dense([float(x1), float(x2)])
    
    make_vector_udf = udf(make_vector, VectorUDT())
    
    df = df_csv.withColumn(
        "id", 
        F.row_number().over(Window.orderBy(F.monotonically_increasing_id()))
    ).withColumn(
        "features",
        make_vector_udf("x1", "x2")
    ).select("id", "features")
    
    # 4. 特征提取和分区
    df_with_coords = df.select(
        "id",
        "features",
        udf_get_x("features").alias("x"),
        udf_get_y("features").alias("y")
    ).withColumn("grid_x", (F.col("x") / GRID_SIZE).cast("int")) \
     .withColumn("grid_y", (F.col("y") / GRID_SIZE).cast("int"))
    
    # 重新分区以确保数据分布
    df_partitioned = df_with_coords.repartition(9, "grid_x", "grid_y")
    
    print(f"数据分区数: {df_partitioned.rdd.getNumPartitions()}")
    
    # 广播全部数据用于边界扩展
    all_data_list = df_with_coords.collect()
    bc_all_data = spark.sparkContext.broadcast(all_data_list)
    
    # 5. 执行分布式 DBSCAN（含边界处理和簇合并）
    result_schema = StructType([
        StructField("id", LongType(), False),
        StructField("cluster", IntegerType(), False)
    ])
    
    # 创建一个包装函数以使用广播变量和分区ID
    def partition_wrapper_with_id(partition_id, iterator):
        return run_dbscan_partition_with_boundary(partition_id, iterator, bc_all_data.value, EPS, MIN_SAMPLES)
    
    # 在每个分区上运行DBSCAN（含边界数据和分区ID）
    # 使用mapPartitionsWithIndex来获取分区ID
    result_rdd = df_partitioned.select("id", "x", "y", "grid_x", "grid_y").rdd \
                               .mapPartitionsWithIndex(partition_wrapper_with_id)
    
    cluster_df = spark.createDataFrame(result_rdd, schema=result_schema)
    
    # 5b. 簇合并：处理跨分区边界的相同簇
    print("\n执行跨分区簇合并...")
    new_cluster_map = merge_crossing_clusters_with_debug(cluster_df, df_with_coords, all_data_list, EPS)
    
    # 使用新的簇ID重新映射结果
    cluster_df_merged = spark.createDataFrame(
        [(int(id_val), int(new_cluster_map[id_val])) for id_val in new_cluster_map.keys()],
        schema=result_schema
    )
    
    # 6. 合并结果
    final_result = df.join(cluster_df_merged, "id") \
                     .select("id", "features", "cluster") \
                     .orderBy("cluster", "id")
    
    # 7. 输出结果
    print("\n" + "="*50)
    print("DBSCAN 聚类结果（含边界处理和簇合并）")
    print("="*50)
    final_result.show(truncate=False)
    
    # 8. 统计信息
    print("\n聚类统计:")
    final_result.groupBy("cluster").count() \
                .orderBy("cluster").show()
    
    # 9. 可选：保存结果到文件
    # final_result.write.mode("overwrite").parquet("/tmp/dbscan_results")
    # print("\n结果已保存到 /tmp/dbscan_results")
    
    spark.stop()
    print("\n任务完成")

if __name__ == "__main__":
    main()