import transfer_matrix2 as trans
import scanpy as sc
import pandas as pd
import numpy as np
import anndata
from scipy.sparse import issparse
import os
import matplotlib


matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scanpy.plotting import spatial

# 设置输出目录
path_to_output_dir = 'D:\\Origin_CDE\\STUDY\\OT\\my_data\\BC\\BC_results_phenotype\\FFPE\\FFPE_results_spaGCN_N_T_good5y\\GW_dual'
os.makedirs(path_to_output_dir, exist_ok=True)

# 加载ST数据
adata1 = sc.read_visium("D:\\Origin_CDE\\STUDY\\OT\\my_data\\BC\\ST\\FFPE")

# 加载bulk数据
bulk_expression_path = "D:\\Origin_CDE\\STUDY\\OT\\my_data\\TCGA-BRCA\\expression_matrix_Normal_TumorGood_5y.tsv"
coor_meta_path = "D:\\Origin_CDE\\STUDY\\OT\\my_data\\TCGA-BRCA\\metadata_Normal_TumorGood_5y.tsv"
adata2 = anndata.read_csv(bulk_expression_path, delimiter="\t")

# 处理坐标和表型信息
coor = pd.read_csv(coor_meta_path, sep="\t").iloc[:, 2:4]
adata2.obsm["spatial"] = np.array(coor)  # 坐标

meta = pd.read_csv(coor_meta_path, sep="\t").iloc[:, 0:2]
meta = meta.set_index(meta.columns[0])
if not all(meta.index == adata2.obs.index):
    print("警告：索引不匹配！尝试按adata2的索引重新排序...")
    meta = meta.reindex(adata2.obs.index)

adata2.obs['phenotype'] = meta.iloc[:, 0]  # 表型


# 基因去重函数
def process_anndata(adata):
    """处理单个 AnnData 对象：按基因平均表达量降序排列并去重"""
    # 计算每个基因的平均表达量
    if issparse(adata.X):
        gene_means = np.array(adata.X.mean(axis=0)).flatten()
    else:
        gene_means = adata.X.mean(axis=0)

    # 创建排序索引 (降序)
    sorted_indices = np.argsort(-gene_means)

    # 按平均表达量降序重新排列基因
    adata_sorted = adata[:, sorted_indices].copy()

    # 去重：保留每个基因第一次出现的（即平均表达量最高的）
    _, unique_idx = np.unique(adata_sorted.var.index, return_index=True)
    keep_mask = np.zeros(adata_sorted.n_vars, dtype=bool)
    keep_mask[unique_idx] = True

    return adata_sorted[:, keep_mask]


# 对两个 AnnData 对象进行处理
adata1 = process_anndata(adata1)
adata2 = process_anndata(adata2)

# 过滤基因和细胞
sc.pp.filter_cells(adata1, min_counts=50)
sc.pp.filter_genes(adata1, min_cells=5)
sc.pp.filter_genes(adata2, min_counts=50)
sc.pp.filter_genes(adata2, min_cells=5)


# ==================== 对空转数据进行预处理====================
# 预处理
adata1.layers["counts"]=adata1.X.copy()
sc.pp.normalize_total(adata1, target_sum=1e4)
adata1.layers["normalized"] = adata1.X.copy()
sc.pp.log1p(adata1)
#n_top_genes=3000, layer="counts", flavor="seurat_v3",,,min_mean=0.0125, max_mean=3, min_disp=0.5,layer="counts"
sc.pp.highly_variable_genes(adata1, min_mean=0.0125, max_mean=3, min_disp=0.5)
adata1 = adata1[:, adata1.var.highly_variable]  #用高变基因
adata1.layers["normalized_log"] = adata1.X.copy()
sc.pp.scale(adata1, max_value=10)
adata1.layers["scaled"] = adata1.X.copy()


adata2.layers["counts"]=adata2.X.copy()
sc.pp.normalize_total(adata2, target_sum=1e4)
adata2.layers["normalized"] = adata2.X.copy()
sc.pp.log1p(adata2)
#n_top_genes=G, layer="counts", flavor="seurat_v3",,, min_mean=0.0125, max_mean=3, min_disp=0.8
sc.pp.highly_variable_genes(adata2,min_mean=0.0125, max_mean=3, min_disp=0.5)
adata2 = adata2[:, adata2.var.highly_variable]
adata2.layers["normalized_log"] = adata2.X.copy()

# 降维和聚类
resolution=2
adata1.X=adata1.layers["scaled"]
sc.tl.pca(adata1, svd_solver='arpack')
sc.pp.neighbors(adata1, n_neighbors=10, n_pcs=20,metric="euclidean",random_state=0)
sc.tl.umap(adata1)

# 显式检查邻居图
if 'neighbors' not in adata1.uns:
    raise RuntimeError("Neighbors graph computation failed!")

# 运行Leiden聚类 - 显式指定参数
try:
    sc.tl.leiden(
        adata1,
        resolution=resolution,
        key_added='leiden',
        adjacency=adata1.obsp['connectivities'],
        directed=False,
        random_state=0
    )
except Exception as e:
    print(f"Leiden clustering failed: {e}")
    # 备选方案：使用Louvain聚类
    print("Attempting Louvain clustering instead...")
    sc.tl.louvain(
        adata1,
        resolution=resolution,
        key_added='leiden',
        adjacency=adata1.obsp['connectivities'],
        random_state=0
    )

print(f"Leiden聚类数量: {adata1.obs['leiden'].nunique()}")

adata1.X=adata1.layers["normalized_log"]
adata2.X=adata2.layers["normalized_log"]

# 取基因交集
common_genes = adata1.var.index.intersection(adata2.var.index)
adata1 = adata1[:, common_genes].copy()
adata2 = adata2[:, common_genes].copy()
print(f"基因交集数量: {len(common_genes)}")

print(f"adata1 最终形状: {adata1.shape}")
print(f"adata2 最终形状: {adata2.shape}")


# ==================== 提取组织学图像信息 =====================
import cv2
from histology_feature import *
# 获取HE图像数组
spatial_key = list(adata1.uns['spatial'].keys())[0]
he_image = adata1.uns['spatial'][spatial_key]['images']['hires']

# 如果图像是BGR格式，转换为RGB（Visium数据通常是RGB格式）
he_image = cv2.cvtColor(he_image, cv2.COLOR_BGR2RGB)

# 提取斑点坐标
spot_coords = {}
for i, (x, y) in enumerate(adata1.obsm['spatial']):
    spot_id = adata1.obs.index[i]
    spot_coords[spot_id] = (int(x), int(y))

# 根据spot裁剪图像
cropped_images = crop_he_image(he_image, spot_coords)
# 用RESNET50提取组织学特征
morph_features = extract_resnet50_features(cropped_images)
# 构建形态特征矩阵
# spot_order = adata1.obs.index.tolist()
# morph_feature_matrix, _ = build_feature_matrix(morph_features, spot_order)
spot_order = adata1.obs.index.tolist()
morph_feature_matrix, valid_spots = build_feature_matrix_fixed(morph_features, spot_order, expected_shape=2048)

print(f"特征矩阵形状: {morph_feature_matrix.shape}")
print(f"有效斑点数量: {len(valid_spots)}")

# PCA降维到50PC
gene_matrix_1 = adata1.layers["normalized_log"]
gene_matrix_2 = adata2.layers["normalized_log"]
# 降维
morph_pc = pca_reduce(morph_feature_matrix, n_components=50)

# 输出形状
#print("gene_1_PCA结果形状:", gene_pc_1.shape)    # (n_spots, 50)
print("形态特征PCA结果形状:", morph_pc.shape)  # (n_spots, 50)

# 保存到adata
adata1.obsm['morph_pc'] = morph_pc


#################### spaGCN（Megaspot） ###########################################################################
# =====================添加spaGCN聚类结果======================
refined_pred = pd.read_csv("D:\\Origin_CDE\\STUDY\\OT\\my_data\\BC\\BC_spaGCN\\FFPE_refined_pred_clusters(10_clusters).csv", index_col=0, header=None)
refined_pred.columns = ["spaGCN_cluster"]  # 重命名列

# 将refined_pred添加到adata1.obs中（确保索引匹配）
adata1.obs = adata1.obs.join(refined_pred)
# 检查spaGCN聚类结果
print(f"spaGCN聚类数量: {adata1.obs['spaGCN_cluster'].nunique()}")
print(f"spaGCN聚类标签: {sorted(adata1.obs['spaGCN_cluster'].unique())}")

# 计算每个spaGCN聚类的平均基因表达
clusters = sorted(adata1.obs['spaGCN_cluster'].unique())
cluster_means = []

for cluster in clusters:
    # 获取属于该聚类的所有细胞
    cluster_mask = adata1.obs['spaGCN_cluster'] == cluster
    cluster_cells = adata1[cluster_mask, :]

    # 计算该聚类所有细胞的平均表达（使用normalized_log层）
    if issparse(cluster_cells.layers["normalized_log"]):
        cluster_mean = np.array(cluster_cells.layers["normalized_log"].mean(axis=0)).flatten()
    else:
        cluster_mean = cluster_cells.layers["normalized_log"].mean(axis=0)

    cluster_means.append(cluster_mean)

# 构建聚类级别的AnnData对象
cluster_labels = [f"Cluster_{c}" for c in clusters]
adata1_cluster = anndata.AnnData(
    X=np.vstack(cluster_means),
    obs=pd.DataFrame(index=cluster_labels),
    var=adata1.var.copy()
)
adata1_cluster.obs['original_cluster'] = clusters

print(f"聚类级别adata1_cluster形状: {adata1_cluster.shape}")

# ==================== 计算每个聚类的平均形态特征 ====================
# 计算每个聚类的平均形态特征
cluster_morph_means = []

for cluster in clusters:
    # 获取属于该聚类的所有细胞
    cluster_mask = adata1.obs['spaGCN_cluster'] == cluster
    cluster_indices = np.where(cluster_mask)[0]

    # 获取这些细胞的形态特征
    if len(cluster_indices) > 0:
        cluster_morph = morph_feature_matrix[cluster_indices, :]
        cluster_morph_mean = cluster_morph.mean(axis=0)
    else:
        # 如果聚类为空，使用全零向量
        cluster_morph_mean = np.zeros(morph_feature_matrix.shape[1])

    cluster_morph_means.append(cluster_morph_mean)

# 构建聚类级别的形态特征矩阵
cluster_morph_matrix = np.vstack(cluster_morph_means)

adata1_cluster.obsm['morph_pc'] = cluster_morph_matrix
print("聚类级别形态特征矩阵形状:", cluster_morph_matrix.shape)

# 保存聚类级别的结果
adata1_cluster.write("st_cluster_level_with_features.h5ad")

# ==================== 计算每个聚类的平均空间坐标 ====================
# 计算每个聚类的平均空间坐标
cluster_spatial_means = []

for cluster in clusters:
    # 获取属于该聚类的所有细胞
    cluster_mask = adata1.obs['spaGCN_cluster'] == cluster
    # 获取这些细胞的空间坐标
    cluster_spatial = adata1.obsm['spatial'][cluster_mask]

    # 计算平均坐标
    if len(cluster_spatial) > 0:
        cluster_spatial_mean = cluster_spatial.mean(axis=0)
    else:
        # 如果聚类为空，使用(0,0)
        cluster_spatial_mean = np.array([0, 0])

    cluster_spatial_means.append(cluster_spatial_mean)

# 构建聚类级别的空间坐标矩阵
cluster_spatial_matrix = np.vstack(cluster_spatial_means)

# 将聚类级别的空间坐标保存到adata1_cluster
adata1_cluster.obsm['spatial'] = cluster_spatial_matrix
print(f"聚类级别空间坐标形状: {cluster_spatial_matrix.shape}")

# ==================== 为聚类级别的adata1_cluster添加一个虚拟的空间数据结构 ====================
# 由于原始代码中的transfer_matrix_dual函数可能需要空间坐标信息，
# 我们为聚类级别的adata1_cluster创建一个虚拟的空间数据结构

if 'spatial' not in adata1_cluster.uns:
    adata1_cluster.uns['spatial'] = {}

# 创建一个虚拟的空间key
spatial_key = 'spaGCN_clusters'

adata1_cluster.uns['spatial'][spatial_key] = {
    'images': {},
    'scalefactors': {
        'tissue_hires_scalef': 1.0,
        'spot_diameter_fullres': 1.0
    }
}

# ==================== 使用聚类级别的表达进行最优传输 ====================
# 注意：这里使用聚类级别的adata1_cluster代替原始的adata1
pi_cluster = trans.transfer_matrix_dual(adata1_cluster, adata2, epsilon=0.01, alpha1=1/3, alpha2=1/3) #epsilon=0.01,
zero_count = pi_cluster.size - np.count_nonzero(pi_cluster)
print(f"聚类级别pi中0元素的个数: {zero_count}")
print(f"聚类级别pi中所有元素的个数: {pi_cluster.size}")

# 保存聚类级别的pi矩阵
output_file_path_cluster = f'{path_to_output_dir}/pi_result_cluster_level.csv'
pd.DataFrame(pi_cluster).to_csv(output_file_path_cluster, index=False)
print(f'聚类级别pi结果已保存到 {output_file_path_cluster}')

# ==================== 将聚类级别的结果映射回原始spot ====================
# 创建一个从聚类标签到索引的映射
cluster_to_idx = {cluster: idx for idx, cluster in enumerate(clusters)}

# 初始化spot级别的pi矩阵 (n_spots × n_bulk_samples)
pi_spot = np.zeros((adata1.n_obs, pi_cluster.shape[1]))

# 将每个spot的pi值设置为其所属聚类的pi值
for i, cluster in enumerate(adata1.obs['spaGCN_cluster']):
    cluster_idx = cluster_to_idx[cluster]
    pi_spot[i, :] = pi_cluster[cluster_idx, :]

# 使用spot级别的pi矩阵进行后续计算
pi = pi_spot

# 保存spot级别的pi矩阵
output_file_path = f'{path_to_output_dir}/pi_result.csv'
pd.DataFrame(pi).to_csv(output_file_path, index=False)
print(f'Spot级别pi结果已保存到 {output_file_path}')
###################################################  MegaSpot  ######################################


####### 矩阵 映射点与点
adata2_obs = adata2.obs.copy()
pheno_map = {"Normal": 0, "Tumor": 1}
adata2_obs["pheno_numeric"] = adata2_obs["phenotype"].map(pheno_map)

# 确保数据类型是数值型
adata2_obs["pheno_numeric"] = pd.to_numeric(adata2_obs["pheno_numeric"], errors='coerce')

# 转为numpy数组（形状：n_obs_adata2 × 1），用于矩阵计算
pheno_array = adata2_obs["pheno_numeric"].values.reshape(-1, 1)
print(f"表型数值数组形状: {pheno_array.shape}")
print(f"Tumor样本数量: {np.sum(pheno_array)}")
print(f"Normal样本数量: {len(pheno_array) - np.sum(pheno_array)}")

print(f"\n耦合矩阵pi形状: {pi.shape}")
print(f"adata2样本数: {adata2.n_obs}")

# 计算Tumor概率：pi（n_spot × n_adata2） × pheno_array（n_adata2 × 1） → （n_spot × 1）
# 结果含义：每个spot对应adata2样本中Tumor表型的加权概率（由pi矩阵的耦合权重决定）
tumor_prob = np.dot(pi, pheno_array).reshape(-1)  # 转为1维向量（n_spot,）
print(f"\ntumor概率向量形状: {tumor_prob.shape}")
print(f"tumor概率范围: {tumor_prob.min():.4f} ~ {tumor_prob.max():.4f}")
print(f"tumor概率均值: {tumor_prob.mean():.4f}")

adata1.obs["tumor_probability"] = tumor_prob


####matplotlib可视化
# 设置绘图风格（可选）
sc.set_figure_params(figsize=(8, 6), dpi=100)
plt.rcParams["font.sans-serif"] = ["Arial"]

# 提取x/y坐标
x = adata1.obsm["spatial"][:, 0]
y = adata1.obsm["spatial"][:, 1]

y = -y

# 绘制散点图（颜色越深表示Tumor概率越高）
fig, ax = plt.subplots(1, 1, figsize=(10, 8))
scatter = ax.scatter(
    x, y,
    c=adata1.obs["tumor_probability"],
    cmap="Reds",  # 红色系：概率越高越红
    s=35,  # 点大小（可根据spot密度调整）
    alpha=0.8,  # 透明度（避免重叠遮挡）
    edgecolors="none",  # 点边缘色（增强区分度）
    linewidths=0.2
)

# 添加颜色条（标注概率范围）
cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
cbar.set_label("Tumor Phenotype Probability", fontsize=12, fontweight="bold")
cbar.ax.tick_params(labelsize=10)

# 设置坐标轴和标题
ax.set_xlabel("Spatial X Coordinate", fontsize=11)
ax.set_ylabel("Spatial Y Coordinate", fontsize=11)
ax.set_title("Spatial Distribution of Tumor Phenotype Probability\n(Calculated from Coupling Matrix pi)",
             fontsize=13, fontweight="bold", pad=20)

# 去除坐标轴刻度（可选，更简洁）
ax.tick_params(axis="both", labelsize=9)

# 保存图片（支持png/svg/pdf格式）
output_fig_path = f"{path_to_output_dir}/Tumor_probability(spatial).png"
plt.tight_layout()
plt.savefig(output_fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\n空间可视化图已保存到: {output_fig_path}")


######################### 取中位数概率（阈值）定义表型 ################################################################
# 计算Tumor概率的中位数（50%分位数）
median_prob = np.percentile(adata1.obs["tumor_probability"], 50)
print(f"\nTumor概率中位数: {median_prob:.4f}")

# 定义表型
adata1.obs["phenotype"] = np.where(
    adata1.obs["tumor_probability"] > median_prob,
    "Tumor",
    "Normal"
)

# 统计表型分布
phenotype_counts = adata1.obs["phenotype"].value_counts()
print("\n表型分布统计:")
print(f"Tumor spot数量: {phenotype_counts.get('Tumor', 0)}")
print(f"Normal spot数量: {phenotype_counts.get('Normal', 0)}")

# 可视化空间表型分布
fig, ax = plt.subplots(figsize=(8, 8))
x = adata1.obsm["spatial"][:, 0]
y = -adata1.obsm["spatial"][:, 1]

# 为不同表型创建颜色映射
phenotype_colors = {"Tumor": "red", "Normal": "lightgrey"}

# 绘制散点图
for phenotype, color in phenotype_colors.items():
    mask = adata1.obs["phenotype"] == phenotype
    ax.scatter(
        x[mask], y[mask],
        c=color,
        label=phenotype,
        s=35,
        alpha=0.8,
        edgecolors="none"
    )

# 添加图例
ax.legend(title="Phenotype", title_fontsize=12, fontsize=10)

# 设置坐标轴和标题
ax.set_xlabel("Spatial X Coordinate", fontsize=11)
ax.set_ylabel("Spatial Y Coordinate", fontsize=11)
ax.set_title("Spatial Distribution of Phenotype\n(Defined by Median Tumor Probability)",
             fontsize=13, fontweight="bold", pad=20)

# 去除坐标轴刻度（可选）
ax.tick_params(axis="both", labelsize=9)

# 保存图片
output_fig_path = f"{path_to_output_dir}/phenotype_spatial_distribution_median.png"
plt.tight_layout()
plt.savefig(output_fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\n表型空间分布图已保存到: {output_fig_path}")

# 可选：保存表型数据到文件
phenotype_output_path = f"{path_to_output_dir}/spot_phenotypes_median_threshold.csv"
adata1.obs[["tumor_probability", "phenotype"]].to_csv(phenotype_output_path)
print(f"表型数据已保存到: {phenotype_output_path}")
##### 取中位数概率（阈值）定义表型 ####################################################################



##### Evaluation ######################################################################################
##### AUC updated code ####
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve, auc, classification_report, confusion_matrix

# 读取注释信息（金标准）
annotations_df = pd.read_csv("D:\\Origin_CDE\\STUDY\\OT\\my_data\\BC\\Ground_Truth\\FFPE.csv")
# 将注释信息添加到AnnData对象
# adata1.obs['standard_phenotype'] = annotations_df['phenotype']
#adata1.obs['standard_seurat_clusters'] = annotations_df['seurat_clusters']

# 将 annotations_df 的索引设置为 barcode
annotations_df_indexed = annotations_df.set_index('barcode')
# 按索引对齐赋值
adata1.obs['standard_phenotype'] = annotations_df_indexed['phenotype']


# 检查结果
print(adata1.obs.head())

### 读取Scissor结果
scissor_df = pd.read_csv("D:\\Origin_CDE\\STUDY\\OT\\my_data\\BC\\BC_Scissor\\FFPE\\scissor_results.csv")
print("\nScissor结果预览:")
print(scissor_df.head())
print(f"Scissor标签分布:")
print(scissor_df['scissor_label'].value_counts())

# 将Scissor结果映射到AnnData对象
# 首先确保索引匹配
scissor_df = scissor_df.set_index('cell_barcode')
scissor_series = scissor_df['scissor_label']

# 将Scissor标签映射到AnnData
adata1.obs['scissor_phenotype'] = scissor_series

# 检查映射结果
print("\nScissor映射结果:")
print(adata1.obs['scissor_phenotype'].value_counts())


##读取scAB结果
scAB_df = pd.read_csv("D:\\Origin_CDE\\STUDY\\OT\\my_data\\BC\\BC_scAB\\FFPE\\scAB_phenotype_predictions.csv")
print("\nscAB结果预览:")
print(scAB_df.head())
print(f"scAB标签分布:")
print(scAB_df['predicted_phenotype'].value_counts())

# 将Scissor结果映射到AnnData对象
# 首先确保索引匹配
scAB_df = scAB_df.set_index('spot_id')
scAB_series = scAB_df['predicted_phenotype']

# 将Scissor标签映射到AnnData
adata1.obs['scAB_phenotype'] = scAB_series

# 检查映射结果
print("\nscAB映射结果:")
print(adata1.obs['scAB_phenotype'].value_counts())


# ##读取spaCET结果
# spaCET_df = pd.read_csv("D:\\Origin_CDE\\STUDY\\OT\\my_data\\HCC\\HCC_SpaCET\\HCC-1L\\SpaCET_pre.csv")
# print("\nspaCET结果预览:")
# print(spaCET_df.head())
# print(f"spaCET标签分布:")
# print(spaCET_df['predicted_phenotype'].value_counts())
#
# # 首先确保索引匹配
# spaCET_df = spaCET_df.set_index('spot_id')
# spaCET_series = spaCET_df['predicted_phenotype']
#
# adata1.obs['spaCET_phenotype'] = spaCET_series
#
# # 检查映射结果
# print("\nspaCET映射结果:")
# print(adata1.obs['spaCET_phenotype'].value_counts())

### AUC计算函数
def calculate_auc(y_true, y_pred, method_name):
    """计算AUC和相关指标"""

    # 将表型转换为数值标签
    phenotype_mapping = {'Normal': 0, 'Tumor': 1}

    # 创建数值标签
    y_true_numeric = y_true.map(phenotype_mapping).values
    y_pred_numeric = y_pred.map(phenotype_mapping).values

    # 检查是否有缺失值
    print(f"\n[{method_name}] 真实标签缺失值: {np.sum(pd.isna(y_true_numeric))}")
    print(f"[{method_name}] 预测标签缺失值: {np.sum(pd.isna(y_pred_numeric))}")

    # 移除缺失值
    valid_indices = ~(pd.isna(y_true_numeric) | pd.isna(y_pred_numeric))
    y_true_numeric = y_true_numeric[valid_indices]
    y_pred_numeric = y_pred_numeric[valid_indices]

    print(f"[{method_name}] 有效样本数: {len(y_true_numeric)}")

    # 计算AUC
    try:
        auc_score = roc_auc_score(y_true_numeric, y_pred_numeric)
        print(f"[{method_name}] AUC Score: {auc_score:.4f}")

        # 计算ROC曲线
        fpr, tpr, thresholds = roc_curve(y_true_numeric, y_pred_numeric)
        roc_auc = auc(fpr, tpr)

        # 绘制ROC曲线
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve: {method_name} vs standard_phenotype')
        plt.legend(loc="lower right")
        plt.grid(True)

        # 保存ROC曲线图
        roc_path = os.path.join(path_to_output_dir, f"roc_curve_{method_name.lower().replace(' ', '_')}.png")
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        print(f"[{method_name}] ROC曲线已保存至: {roc_path}")
        plt.close()

        # 计算其他评估指标
        print(f"\n[{method_name}] === 分类报告 ===")
        print(classification_report(y_true_numeric, y_pred_numeric, target_names=['Normal', 'Tumor']))

        # 计算混淆矩阵
        cm = confusion_matrix(y_true_numeric, y_pred_numeric)
        print(f"[{method_name}] === 混淆矩阵 ===")
        print(cm)

        # 可视化混淆矩阵
        plt.figure(figsize=(6, 5))
        plt.grid(False)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Predicted Normal', 'Predicted Tumor'],
                    yticklabels=['True Normal', 'True Tumor'])
        plt.title(f'Confusion Matrix: {method_name} vs standard_phenotype')
        plt.tight_layout()

        # 保存混淆矩阵图
        cm_path = os.path.join(path_to_output_dir, f"confusion_matrix_{method_name.lower().replace(' ', '_')}.png")
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"[{method_name}] 混淆矩阵已保存至: {cm_path}")
        plt.close()

        # 计算准确率
        accuracy = np.sum(y_true_numeric == y_pred_numeric) / len(y_true_numeric)
        print(f"[{method_name}] 准确率: {accuracy:.4f}")

        # 新增：计算F1分数
        from sklearn.metrics import f1_score
        f1_macro = f1_score(y_true_numeric, y_pred_numeric, average='macro')
        f1_weighted = f1_score(y_true_numeric, y_pred_numeric, average='weighted')
        f1_by_class = f1_score(y_true_numeric, y_pred_numeric, average=None)

        print(f"[{method_name}] F1分数 - 各类别: {f1_by_class}")
        print(f"[{method_name}] 宏平均F1: {f1_macro:.4f}, 加权平均F1: {f1_weighted:.4f}")

        # 计算一致性统计
        consistency_df = pd.DataFrame({
            'standard_phenotype': y_true[valid_indices],
            'predicted_phenotype': y_pred[valid_indices],
            'consistent': y_true[valid_indices] == y_pred[valid_indices]
        })

        print(f"[{method_name}] === 一致性统计 ===")
        print(consistency_df['consistent'].value_counts())
        consistency_rate = consistency_df['consistent'].mean()
        print(f"[{method_name}] 一致性比例: {consistency_rate:.4f}")

        return {
            'auc_score': auc_score,
            'accuracy': accuracy,
            'f1_macro': f1_macro,  # 新增F1分数
            'f1_weighted': f1_weighted,  # 新增加权F1分数
            'f1_by_class': f1_by_class.tolist(),  # 新增各类别F1分数
            'consistency_rate': consistency_rate,
            'confusion_matrix': cm
        }

    except Exception as e:
        print(f"[{method_name}] 计算AUC时出错: {e}")
        return None


### 运行AUC计算
results_summary = {}

# 1. OT方法AUC计算
print("=" * 50)
print("OT")
print("=" * 50)
results_summary['OT_method'] = calculate_auc(
    adata1.obs['standard_phenotype'],
    adata1.obs['phenotype'],
    "OT(spa) Method"
)

# 2. Scissor方法AUC计算
print("\n" + "=" * 50)
print("Scissor方法评估")
print("=" * 50)
# 处理Scissor标签映射
# 根据Scissor结果，将pos映射为Tumor，neg和0映射为Normal
scissor_mapping = {'pos': 'Tumor', 'neg': 'Normal', '0': 'Normal'}
adata1.obs['scissor_phenotype_mapped'] = adata1.obs['scissor_phenotype'].map(scissor_mapping)

print("Scissor标签映射后分布:")
print(adata1.obs['scissor_phenotype_mapped'].value_counts())

results_summary['scissor_method'] = calculate_auc(
    adata1.obs['standard_phenotype'],
    adata1.obs['scissor_phenotype_mapped'],
    "Scissor Method"
)

# 3. scAB方法AUC计算
print("\n" + "=" * 50)
print("scAB方法评估")
print("=" * 50)

results_summary['scAB_method'] = calculate_auc(
    adata1.obs['standard_phenotype'],
    adata1.obs['scAB_phenotype'],
    "scAB Method"
)

# # 3. spaCET方法AUC计算
# print("\n" + "=" * 50)
# print("spaCET方法评估")
# print("=" * 50)
#
# results_summary['spaCET_method'] = calculate_auc(
#     adata1.obs['standard_phenotype'],
#     adata1.obs['spaCET_phenotype'],
#     "spaCET Method"
# )


### 可视化比较
# 创建综合比较图
fig, axes = plt.subplots(3, 3, figsize=(18, 12))

plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 12

# 定义表型颜色映射 - 使用明显的对比色
phenotype_colors = {
    'Normal': 'lightgrey',
    'Tumor': '#FF6B6B'
}

# 定义一致性颜色映射 - 使用与表型不同的颜色
consistency_colors = {
    'Consistent': 'lightgrey',
    'Inconsistent': 'blue'
}

# 第一行：原有方法
sc.pl.spatial(adata1, color='standard_phenotype', ax=axes[0, 0],
              title='Standard Phenotype (Ground Truth)',
              show=False, spot_size=150, palette=phenotype_colors)

sc.pl.spatial(adata1, color='phenotype', ax=axes[0, 1],
              title='OT Prediction',
              show=False, spot_size=150, palette=phenotype_colors)

# 原有方法一致性
adata1.obs['OT_consistent'] = (adata1.obs['standard_phenotype'] == adata1.obs['phenotype']).map(
    {True: 'Consistent', False: 'Inconsistent'}).astype('category')
sc.pl.spatial(adata1, color='OT_consistent', ax=axes[0, 2],
              title='OT Consistency',
              show=False, spot_size=150, palette=consistency_colors)

# 第二行：Scissor方法
sc.pl.spatial(adata1, color='standard_phenotype', ax=axes[1, 0],
              title='Standard Phenotype (Ground Truth)',
              show=False, spot_size=150, palette=phenotype_colors)

sc.pl.spatial(adata1, color='scissor_phenotype_mapped', ax=axes[1, 1],
              title='Scissor Prediction',
              show=False, spot_size=150, palette=phenotype_colors)

# Scissor方法一致性
adata1.obs['scissor_consistent'] = (adata1.obs['standard_phenotype'] == adata1.obs['scissor_phenotype_mapped']).map(
    {True: 'Consistent', False: 'Inconsistent'}).astype('category')
sc.pl.spatial(adata1, color='scissor_consistent', ax=axes[1, 2],
              title='Scissor Consistency',
              show=False, spot_size=150, palette=consistency_colors)

# 第三行：scAB方法
sc.pl.spatial(adata1, color='standard_phenotype', ax=axes[2, 0],
              title='Standard Phenotype (Ground Truth)',
              show=False, spot_size=150, palette=phenotype_colors)

sc.pl.spatial(adata1, color='scAB_phenotype', ax=axes[2, 1],
              title='scAB Prediction',
              show=False, spot_size=150, palette=phenotype_colors)

# scAB方法一致性
adata1.obs['scAB_consistent'] = (adata1.obs['standard_phenotype'] == adata1.obs['scAB_phenotype']).map(
    {True: 'Consistent', False: 'Inconsistent'}).astype('category')
sc.pl.spatial(adata1, color='scAB_consistent', ax=axes[2, 2],
              title='scAB Consistency',
              show=False, spot_size=150, palette=consistency_colors)

# # 第四行：spaCET方法
# sc.pl.spatial(adata1, color='standard_phenotype', ax=axes[3, 0],
#               title='Standard Phenotype (Ground Truth)',
#               show=False, spot_size=150, palette=phenotype_colors)
#
# sc.pl.spatial(adata1, color='spaCET_phenotype', ax=axes[3, 1],
#               title='spaCET Prediction',
#               show=False, spot_size=150, palette=phenotype_colors)
#
# # spaCET方法一致性
# adata1.obs['spaCET_consistent'] = (adata1.obs['standard_phenotype'] == adata1.obs['spaCET_phenotype']).map(
#     {True: 'Consistent', False: 'Inconsistent'}).astype('category')
# sc.pl.spatial(adata1, color='spaCET_consistent', ax=axes[3, 2],
#               title='spaCET Consistency',
#               show=False, spot_size=150, palette=consistency_colors)

# 调整子图间距
plt.tight_layout()

# 保存综合比较图
comparison_path = os.path.join(path_to_output_dir, "method_comparison_spatial.png")
plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
print(f"方法比较空间图已保存至: {comparison_path}")
plt.close()

### 性能比较条形图
### 性能比较条形图（修改版本）
methods_comparison = []
if results_summary['OT_method']:
    methods_comparison.append({
        'Method': 'OT',
        'AUC': results_summary['OT_method']['auc_score'],
        'F1_Score': results_summary['OT_method']['f1_macro'],
        'Consistency': results_summary['OT_method']['consistency_rate']
    })

if results_summary['scissor_method']:
    methods_comparison.append({
        'Method': 'Scissor',
        'AUC': results_summary['scissor_method']['auc_score'],
        'F1_Score': results_summary['scissor_method']['f1_macro'],
        'Consistency': results_summary['scissor_method']['consistency_rate']
    })

if results_summary['scAB_method']:
    methods_comparison.append({
        'Method': 'scAB',
        'AUC': results_summary['scAB_method']['auc_score'],
        'F1_Score': results_summary['scAB_method']['f1_macro'],
        'Consistency': results_summary['scAB_method']['consistency_rate']
    })

# if results_summary['spaCET_method']:
#     methods_comparison.append({
#         'Method': 'spaCET',
#         'AUC': results_summary['spaCET_method']['auc_score'],
#         'F1_Score': results_summary['spaCET_method']['f1_macro'],
#         'Consistency': results_summary['spaCET_method']['consistency_rate']
#     })
if methods_comparison:
    comparison_df = pd.DataFrame(methods_comparison)

    # 设置绘图风格
    plt.style.use('default')
    fig, ax = plt.subplots(1, 1, figsize=(13, 5))  # 增加宽度为图例腾出空间

    # 颜色 - 使用更鲜明的配色
    colors = ['#8FAADC', '#A9D18E', '#FFE699', '#F7BF67']
    colors = colors[:len(methods_comparison)]  # 只取需要数量的颜色

    # 设置条形图参数
    bar_width = 0.25
    metrics = ['AUC', 'F1_Score', 'Consistency']
    metric_names = ['AUC Score', 'F1 Score', 'Consistency Rate']

    # 首先获取方法列表
    methods = comparison_df['Method'].tolist()

    # 计算x轴位置
    x_pos = np.arange(len(metrics))

    # 为每个方法绘制条形图
    for i, method in enumerate(methods):
        values = [comparison_df.loc[comparison_df['Method'] == method, metric].values[0] for metric in metrics]
        ax.bar(x_pos + i * bar_width, values, bar_width,
               label=method, color=colors[i], alpha=0.85,
               edgecolor='white', linewidth=1.5)

    # 设置图表样式
    ax.set_xlabel('Performance Metrics', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_ylabel('Score', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_title('Performance Comparison Across Methods',
                 fontsize=16, fontweight='bold', pad=20)

    # 设置x轴标签
    ax.set_xticks(x_pos + (len(methods) - 1) * bar_width / 2)
    ax.set_xticklabels(metric_names, fontsize=12, fontweight='bold')

    # 设置y轴
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.tick_params(axis='y', labelsize=11)

    # 添加网格线
    ax.grid(True, axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)

    # 添加数值标签
    for i, method in enumerate(methods):
        values = [comparison_df.loc[comparison_df['Method'] == method, metric].values[0] for metric in metrics]
        for j, value in enumerate(values):
            ax.text(x_pos[j] + i * bar_width, value + 0.01, f'{value:.4f}',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 修改：将图例放在图表右侧外部
    ax.legend(loc='upper left', bbox_to_anchor=(1, 0.7), frameon=True, fancybox=True,
              fontsize=12, framealpha=0.9, title='Methods', title_fontsize=12)

    # 移除上边框和右边框 - 只保留左下边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    # 修改：调整布局，为右侧图例留出空间
    plt.tight_layout(rect=[0, 0, 0.85, 1])  # 右边留出15%的空间

    # 保存图片
    performance_path = os.path.join(path_to_output_dir, "performance_comparison.png")
    plt.savefig(performance_path, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', transparent=False)

    # 同时保存PDF格式用于发表
    pdf_performance_path = os.path.join(path_to_output_dir, "performance_comparison.pdf")
    plt.savefig(pdf_performance_path, bbox_inches='tight',
                facecolor='white', edgecolor='none')

    print(f"性能比较图已保存至: {performance_path}")
    print(f"PDF版本已保存至: {pdf_performance_path}")
    plt.close()



### 保存评估结果
### 保存评估结果（修改版本）
results_list = []
for method_name, result in results_summary.items():
    if result:
        results_list.append({
            'Method': method_name,
            'AUC': result['auc_score'],
            'Accuracy': result['accuracy'],  # 保留准确率用于记录
            'F1_Macro': result['f1_macro'],  # 新增F1分数
            'F1_Weighted': result['f1_weighted'],  # 新增加权F1分数
            'Consistency_Rate': result['consistency_rate']
        })

# 保存详细结果
if results_list:
    results_df = pd.DataFrame(results_list)
    results_path = os.path.join(path_to_output_dir, "evaluation_results_comprehensive.csv")
    results_df.to_csv(results_path, index=False)
    print(f"综合评估结果已保存至: {results_path}")

    print("\n=== 最终性能总结 ===")
    print(results_df)

print(f"\n所有图表和结果已保存至: {path_to_output_dir}")
