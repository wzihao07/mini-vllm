'''对应真实文件：vllm/v1/core/kv_cache_planning.py（:1565 起）'''
"""KV 图纸的诞生。HiSparse 的四组在这一步被造出来。"""


def get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups) -> list:
    '''真实 docstring 原话（五步，逐条）：
    1. Merge the KV cache specs of all workers（合各 worker 的规格）
    2. Generate the KV cache groups based on the layer ratio of the whole
       model（分组——HiSparse 模型里一个 MLA 层靠字符串手术派生多个实例：
       f"{layer}.hisparse_hot" / f"{layer}.hisparse_resident"，
       于是四组＝source（host）/ resident / hot / indexer）
    3. Handle auto-fit max_model_len and memory checks
    4. Generate the KV cache configs for each worker based on the grouping
       strategy（定容：热区 blocks_per_request=cdiv(device_buffer_size,128)、
       host 池按预算、resident 装满剩余显存、indexer 全量）
    5. Change the num_blocks of each worker to the smallest among all
       workers（多卡取各 rank 最小值——全局收敛，"编排"）
    入参：kv_cache_specs（executor.get_kv_cache_specs() 来的每 worker 规格）、
    available_memory（每 worker 可用字节，profile 遍量的）、
    global_kv_cache_groups（get_global_kv_cache_groups 的产物）
    '''
    return [KVCacheConfig(...)]


from vllm.v1.kv_cache_interface import KVCacheConfig  # 真实定义处；下方为教学展开


class KVCacheConfig:  # （教学展开，同上 import 的真实类）
    '''图纸纯数据对象：分组＋每组块数＋每层张量 offset/size。
    到这里为止一个字节显存都没动——分配在 worker 的第二遍跑'''

    def __init__(self, groups, num_blocks):
        self.kv_cache_groups = groups
        self.num_blocks = num_blocks
        '''source 组编号'''
        self.host_group_ids = [0]
        '''host 池块数（kvworker 用）'''
        self.hisparse_host_num_blocks = num_blocks
