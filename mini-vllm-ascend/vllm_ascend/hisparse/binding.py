'''对应真实文件：vllm_ascend/hisparse/binding.py（252 行）'''
"""绑定期：KV 图纸落成后，把张量视图对齐、把 indexer 池交接给运行时。

发生在 NPUModelRunner.initialize_kv_cache（施工）之后、首个前向之前——
绑定期拿到的张量地址从此固定（图捕获的前提之一）。
"""


def _align_hisparse_slab_views(kv_cache_config, kv_caches) -> list:
    '''真实 :22：把 HiSparse 各池的张量按 slab（大块连续区）对齐——
    同一 slab 内的池共享底层存储视图，块表才能跨池复用'''


def prepare_hisparse_cache_views(*args, **kwargs):
    '''真实 :64：入口——为 hot/resident/source 池准备对齐后的视图'''


def align_hisparse_indexer_specs(*args, **kwargs):
    '''真实 :79：indexer 池的规格对齐（与 MLA 池的几何对上，
    行引用才能跨池换算）'''


def get_hisparse_indexer_specs(*args, **kwargs):
    '''真实 :114：取出全部 indexer 层的规格（绑定期给 resolver 用）'''


def hisparse_indexer_transfer_views(caches, layer) -> tuple:
    '''真实 :130：传输视图——P/D 分离（prefill/decode 分机）时 indexer
    池在两机间的交接视图'''


def _validate_indexer_spec(spec) -> None:
    '''真实 :139：规格校验（fail-fast：dtype/形状/量化路线不合法立即 raise）'''


def _quantized_indexer_views(cache, spec):
    '''真实 :156：量化 indexer 视图（C8：值与刻度分离存放）'''


def write_hisparse_indexer_c8(key, scale, values, scales, slots) -> None:
    '''真实 :193：indexer K 池的 C8 写入（值/刻度按槽位写）
    ——对应 triton kernel sfa_indexer_store（经 triton-ascend 上 NPU）'''


def _bind_indexer_views(*args, **kwargs):
    '''真实 :224：最终绑定——把对齐好的视图挂进 runtime，
    至此 indexer 池、hot/resident 池、resolver 工作区各就各位'''
