import numpy as np
import anndata as ad
from anndata import AnnData
from scipy.sparse import issparse
from typing import List, Tuple, Optional
import ot
from utils import *
import pandas as pd

def transfer_matrix(
    adata1: AnnData, 
    adata2: AnnData, 
    layer: str = "X",
    spatial_key: str = "spatial",
    alpha: float = 0.1, 
    epsilon = 0.01,
    rho = np.inf,
    G_1 = None,
    G_2 = None,
    **kwargs
):
    
    
    """
    Calculates transfer matrix between two time. 
    
    Args:
        adata1: the first time(source) data.
        adata2: the second time(target) data.
        layer: If ``'X'``, uses ``.X`` to calculate dissimilarity between spots, otherwise uses the representation given by ``.layers[layer]``.
        spatial_key: Key in .obsm containing coordinates for each cell.
        alpha:  Alignment tuning parameter. Note:0 <= alpha <= 1. When ``alpha = 0`` only the gene expression data is taken into account,
               while ``alpha =1`` only the spatial coordinates are taken into account.
        epsilon: weight for entropy regularization term,defaults to 1.0.
        rho: weight for KL divergence penalizing unbalanced transport,defaults to 100.0.
        G_1: distance matrix within spatial data 1 (spots, spots),defult is None.
        G_2: distance matrix within spatial data 2(spots, spots),defult is None.
        
   
    Returns:
        matrix(dim:n_obs*m_obs) of transition probability.
    """
    ## data process
    common_genes = list(set(adata1.var.index)&set(adata2.var.index))
    adata1 = adata1[:, common_genes]
    adata2 = adata2[:, common_genes]
    
    ## get gene expression matrix
    exp_martix_1 = get_exp_matrix(adata1)
    exp_martix_2 = get_exp_matrix(adata2)
    
    ## Calculate spatial coordinates diatances
    spa_dist_1 = spatial_dist(adata1)
    #spa_dist_2 = spatial_dist(adata2)
    #spa_dist_2=gene_dist(exp_martix_2,exp_martix_2) #用KL计算C^bulk.X
    spa_dist_2 = gene_dist(exp_martix_2,exp_martix_2,gene_method='euclidean')    #用eucli计算C^bulk.X
    
    ## Calculate gene expression dissimilarity
    M = gene_dist(exp_martix_1,exp_martix_2)
    
    ## init distributions
    weight_matrix = np.exp(1-M)
    p_1 = np.sum(weight_matrix, axis=1)
    p_2 = np.sum(weight_matrix, axis=0)
    p_1 = p_1/np.sum(p_1)
    p_2 = p_2/np.sum(p_2)
    
    ## Run unbalanced ot
    if alpha > 0.0:
        if G_1 is None:
            G_1 = spa_dist_1/np.max(spa_dist_1)
        if G_2 is None:
            G_2 = spa_dist_2/np.max(spa_dist_2)
    ## 01. None Graph structure
    # balanced ot, rho=inf
    if alpha == 0.0 and np.isinf(rho):
        pi = ot.sinkhorn(p_1, p_2, M, epsilon,numItermax=1000)
    # unbalanced ot,rho<inf
    elif alpha == 0.0 and not np.isinf(rho):
        pi = uot(p_1, p_2, M, epsilon, rho = rho)
    ## 02. Graph structure considered
    else:
        pi = usot(p_1, p_2, M, G_1, G_2, alpha, epsilon = epsilon, rho = rho)
    
    return pi


def transfer_matrix_dual(
        adata1: AnnData,
        adata2: AnnData,
        layer: str = "X",
        spatial_key: str = "spatial",
        morph_key: str = "morph_pc",  # 新增形态学PCA键名
       # gene_key_1: str = "gene_pc",
       # gene_key_2: str = "gene_pc",
        alpha1: float = 0.1,
        alpha2: float = 0.1,  # 第二个GW度量的权重
        epsilon: float = 0.01,
        rho: float = np.inf,
        G_1: np.ndarray = None,
        G_2: np.ndarray = None,
        G_3: np.ndarray = None,  # 第二个GW度量的源域内部距离（形态学）
        G_4: np.ndarray = None,  # 第二个GW度量的目标域内部距离（基因表达）
        **kwargs
):
    """
    Calculates transfer matrix between two time points with dual GW metrics.

    Args:
        adata1: the first time(source) data.
        adata2: the second time(target) data.
        layer: If ``'X'``, uses ``.X`` to calculate dissimilarity between spots, otherwise uses the representation given by ``.layers[layer]``.
        spatial_key: Key in .obsm containing coordinates for each cell.
        morph_key: Key in .obsm containing morphological PCA coordinates for each cell.
        alpha1:  First GW alignment tuning parameter (for spatial distances).
        alpha2:  Second GW alignment tuning parameter (for morphological distances).
        epsilon: weight for entropy regularization term, defaults to 0.01.
        rho: weight for KL divergence penalizing unbalanced transport, defaults to inf.
        G_1: first distance matrix within spatial data 1 (spots, spots), default is None.
        G_2: first distance matrix within spatial data 2 (spots, spots), default is None.
        G_3: second distance matrix within spatial data 1 (morphological distances), default is None.
        G_4: second distance matrix within spatial data 2 (gene expression distances), default is None.

    Returns:
        matrix(dim:n_obs*m_obs) of transition probability.
    """
    ## data process
    common_genes = list(set(adata1.var.index) & set(adata2.var.index))
    adata1 = adata1[:, common_genes]
    adata2 = adata2[:, common_genes]

    ## get gene expression matrix
    exp_matrix_1 = get_exp_matrix(adata1)
    exp_matrix_2 = get_exp_matrix(adata2)
    #exp_matrix_1 = adata1.obsm[gene_key_1]
    #exp_matrix_2 = adata2.obsm[gene_key_2]

    ## Calculate distance matrices for GW metrics
    # 第一个GW度量：空间距离
    spa_dist_1 = spatial_dist(adata1, spatial_key=spatial_key)
    gene_dist_2 = gene_dist(exp_matrix_2, exp_matrix_2, gene_method='euclidean')

    # 第二个GW度量：形态学PCA距离和基因表达距离
    morph_dist_3 = gene_dist(adata1.obsm[morph_key], adata1.obsm[morph_key], gene_method='euclidean')
    gene_dist_4 = gene_dist(exp_matrix_2, exp_matrix_2, gene_method='euclidean')

    ## Calculate gene expression dissimilarity between datasets
    M = gene_dist(exp_matrix_1, exp_matrix_2)

    ## init distributions
    weight_matrix = np.exp(1 - M)
    p_1 = np.sum(weight_matrix, axis=1)
    p_2 = np.sum(weight_matrix, axis=0)
    p_1 = p_1 / np.sum(p_1)
    p_2 = p_2 / np.sum(p_2)

    ## Prepare distance matrices for GW metrics
    # 第一个GW度量：空间距离（归一化）
    if alpha1 > 0.0:
        if G_1 is None:
            G_1 = spa_dist_1 / np.max(spa_dist_1)
        if G_2 is None:
            G_2 = gene_dist_2 / np.max(gene_dist_2)

    # 第二个GW度量：形态学PCA距离和基因表达距离（归一化）
    if alpha2 > 0.0:
        if G_3 is None:
            G_3 = morph_dist_3 / np.max(morph_dist_3)
        if G_4 is None:
            G_4 = gene_dist_4 / np.max(gene_dist_4)

    ## Run optimal transport
    # Case 1: No graph structure (both alpha1 and alpha2 are 0)
    if alpha1 == 0.0 and alpha2 == 0.0:
        if np.isinf(rho):
            pi = ot.sinkhorn(p_1, p_2, M, epsilon, numItermax=1000)  #numItermax=1000
        else:
            pi = uot(p_1, p_2, M, epsilon, rho=rho)

    # Case 2: Single GW metric (only one alpha > 0)
    elif (alpha1 > 0.0 and alpha2 == 0.0) or (alpha1 == 0.0 and alpha2 > 0.0):
        # 如果只有一个alpha大于0，使用单GW度量的USOT
        if alpha1 > 0.0:
            pi = usot(p_1, p_2, M, G_1, G_2, alpha1, epsilon=epsilon, rho=rho)
        else:
            pi = usot(p_1, p_2, M, G_3, G_4, alpha2, epsilon=epsilon, rho=rho)

    # Case 3: Dual GW metrics (both alpha1 and alpha2 > 0)
    else:
        pi = usot_dual_gw(p_1, p_2, M, G_1, G_2, G_3, G_4, alpha1, alpha2,
                          epsilon=epsilon, rho=rho)

    return pi


def generate_animate_input(
    pi_list:List=[np.array],
    adata_list:List=[AnnData],
    spatial_key:str='spatial',
    time:str='batch',
    annotation:str='Celltype'
):  
    """
    Generate animate transfer input of two or more times. 
    
    Args:
        pi_list: transfer matrix (nd.array) list.
        adata_list: AnnData list.
        spatial_key: Key in .obsm containing coordinates for each cell.
        time: time Key in .obs.
        annotation: cell type Key in .obs.
    Returns:
        DataFrame of transfer info between all times, as input of dispaly animate plot.

    """
    ## 1.check adata.obs contains keys:x,y,time.
    for i,adata in enumerate(adata_list):
        
        if adata.obs.columns.isin(['x','y','time','cell_id','annotation']).sum() == 5:
            pass
        else:
            adata_list[i]= pre_check_adata(adata,spatial_key=spatial_key,time=time,annotation=annotation)

    ## 2.merge transfer matrix data for two or more time, return pi_matrix, such as slice1,slice2,slice3,......
    map_list=[]
    for i in range(0,len(adata_list)-1):
        map_data,pi=pi_process(pi_list[i],adata_list[i],adata_list[i+1])
        map_data['slice'+str(i+1)] =pi.index
        map_data['slice'+str(i+2)]=pi.idxmax(axis=1)
        map_data['pi_value'+str(i+1)]=pi.max(axis=1)
        map_list.append(map_data)
        if i >=1 and i <= len(adata_list)-1:
             # map_list[i]=pd.merge(map_list[i-1], map_list[i], left_on='slice'+str(i+1), right_on='slice'+str(i+1)).drop(
             #             ['pi_value'+str(i),'pi_value'+str(i+1)], axis=1)
            map_list[i]=pd.merge(map_list[i-1], map_list[i], left_on='slice'+str(i+1), right_on='slice'+str(i+1))                  
    if len(pi_list) == 1:
        #map_list[-1] =map_list[0].drop(['pi_value'+str(i+1)], axis=1)
        map_list[-1] =map_list[0]
    pi_matrix = map_list[-1]
    pi_matrix_picol = pi_matrix.copy()
    pi_matrix.drop(columns=pi_matrix.columns[pi_matrix.columns.str.startswith('pi')], inplace=True)
    
    ## 3.merge adata.obs for two or more time.
    data_info = pd.concat(([i.obs for i in adata_list]),axis = 0)
    
    ## 4.merge pi_matrix & data_info, to add coord info and annotation
    for i, element in enumerate(map_list[-1].columns):
        pi_matrix = pd.merge(pi_matrix, data_info, left_on=element, right_on='cell_id').drop(['time','cell_id'], axis=1)
    
    ## 4.1 get sub columns,slice1,annotation,x,y
    pi_matrix_columns = pi_matrix.columns.to_list()   
    slice_list = map_list[-1].columns.to_list()
    annotation_list = [i for i in pi_matrix_columns if i.startswith("annotation")]
    x_list = [i for i in pi_matrix_columns if i.startswith("x")]
    y_list = [i for i in pi_matrix_columns if i.startswith("y")]
    lable_list = slice_list + annotation_list + x_list + y_list
    pi_matrix_coord = pi_matrix[lable_list]
    ## 4.2 rename sub solumns.
    annotation_dic = {ele:"slice"+str(i+1)+"_annotation" for i,ele in enumerate(annotation_list)}
    x_dic = {ele:"slice"+str(i+1)+"_x" for i,ele in enumerate(x_list)}
    y_dic = {ele:"slice"+str(i+1)+"_y" for i,ele in enumerate(y_list)}
    pi_matrix_coord=pi_matrix_coord.rename(columns={**annotation_dic,**x_dic,**y_dic})
   
    ## 4.3 calculate transfer line slop and intercept.
    for i, element in enumerate(slice_list):
        if i >=1 and i <= len(slice_list)-1:
            pi_matrix_coord['k_line_'+str(i)+str(i+1)]=(pi_matrix_coord["slice"+str(i)+"_y"] -pi_matrix_coord["slice"+str(i+1)+"_y"]) / (pi_matrix_coord["slice"+str(i)+"_x"] - pi_matrix_coord["slice"+str(i+1)+"_x"])
            pi_matrix_coord['b_line_'+str(i)+str(i+1)] = pi_matrix_coord["slice"+str(i)+"_y"] -pi_matrix_coord['k_line_'+str(i)+str(i+1)]*pi_matrix_coord["slice"+str(i)+"_x"]
    
    ## add 
    for col in pi_matrix_picol.columns:  
        if col.startswith('pi'):  
            pi_matrix_coord[col] = pi_matrix_picol[col]
    ## return pandas as animate_transfer input.
    return pi_matrix_coord

def pi_process(
    pi,
    adata1,
    adata2,
):  
    """
    transfer matrix process to get DataFrame. 
    """
    pi = pd.DataFrame(pi)
    pi.index = adata1.obs.index
    pi.columns = adata2.obs.index
    map_data = pd.DataFrame(index=pi.index)
    return map_data,pi

def map_data(pi,adata1,adata2):
    map_data,pi=pi_process(pi,adata1,adata2)
    map_data['slice1'] =pi.index
    map_data['slice2']=pi.idxmax(axis=1)
    map_data['pi_value']=pi.max(axis=1)
    return map_data
