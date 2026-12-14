'''对应真实文件：vllm_ascend/hisparse/pcp.py（185 行）'''
"""PCP（draft 路径）：投机解码与 HiSparse 的桥（扩展件）。

PCP＝Prefill-Compute-Prefill 的 draft 加速路径——speculator 产生的
draft 层也要走 HiSparse 池，本文件处理 draft 的元数据/装载/镜像差异。
不属 HiSparse 主读路径，作为扩展件收录。
"""


def prepare_pcp_query_metadata(metadata, states, local_states, world_size):
    '''真实 :15：draft 查询元数据（多副本 gather）'''

def get_pcp_write_request_ids(global_batch, gather_indices, write_mask):
    '''真实 :28：draft 写回的请求号集合'''

def prepare_pcp_query_states(cache, metadata):
    '''真实 :36：draft 查询状态准备'''

def hisparse_write_target(cache, metadata, num_input_rows, num_slot_rows):
    '''真实 :45：draft 写入目标（行/槽规划）'''

def prepare_pcp_mirror_staging(worker):
    '''真实 :55：draft 的镜像登台（host_mirror 的 draft 变体）'''


class PCPHiSparseConnector(ActiveKVConnector):
    '''真实 :67：PCP 连接器——把 draft 路径接进连接器协议'''

    def __init__(self, connector, manager, block_tables, host_group_id):
        '''真实 :70：持主连接器＋块表＋host 组号'''

    def prepare_draft_prefill(self):
        '''真实 :103：draft prefill 前的准备'''

    def prepare_draft_decode(self):
        '''真实 :110：draft decode 前的准备（indexer.supports_pcp 的消费端）'''

    def _start_load_kv(self):
        '''真实 :148：开始装载（sync 加载立即启动——与主路径
        start_load_kv 同款协议）'''
