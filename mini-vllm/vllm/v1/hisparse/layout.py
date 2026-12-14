'''对应真实文件：vllm/v1/hisparse/layout.py（:40/:48/:85）'''
"""HiSparse 的分组布局：真实顶层是 HiSparseLayout（dataclass）＋
get_hisparse_kv_cache_groups（把规格分派成 source/device 组）＋
get_hisparse_host_pool_bytes。

各 spec 类（HiSparseHostSpec/HiSparseResidentSpec/HiSparseHotSpec）真实
定义在 vllm/v1/kv_cache_interface.py，这里只列语义。
"""


class HiSparseLayout:
    """:40 真实 dataclass：source_group / device_groups / host_num_blocks /
    host_block_stride / shared_host_pool——四组的布局快照"""

    source_group: "KVCacheGroupSpec"
    device_groups: list
    host_num_blocks: int


def get_hisparse_kv_cache_groups(kv_cache_specs):
    ''':48 把各层规格分派：host 池一组＋设备组若干；
    :159 每请求热区块数＝cdiv(device_buffer_size, gpu_block_size)'''
    ...


def get_hisparse_host_pool_bytes(vllm_config) -> int:
    ''':85 host 池字节数预算'''
    ...
