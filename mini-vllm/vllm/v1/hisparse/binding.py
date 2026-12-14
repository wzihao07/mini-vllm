'''对应真实文件：vllm/v1/hisparse/binding.py（v0.34.0 行号）'''
"""绑定阶段：把分配好的张量和三张表接到干活者/句柄上。

关键事实（讲稿站 8 遗留第 7 条挂起验证的就是这里）：
hot_block_table 与 input_block_tables[hot组] 是同一张表的两个名字（传引用不拷贝）。
"""


def bind_hisparse_kv_caches(forward_context, kv_cache_config, kv_caches, block_tables, host_pool):
    '''
    ── resident 组绑定（:226-265）─────────────────────────────
    :239-243 造 residency 表：形状 (驻留组数, max_num_reqs, max_num_pages)，
    初始全 0（null）。注意它的行号是 **state row**（持久），不是 batch 行——
    runtime.py:455 注释原话 "persistent table by request state row"
    '''
    residency = zeros((num_resident_groups, max_num_reqs, max_num_pages), dtype=int32)
    for resident_source_index, (group_id, group) in enumerate(resident_groups):
        '''形如 "layer3.hisparse_resident"'''
        for cache_name in group.layer_names:
            '''字符串手术拆回 "layer3"'''
            layer_name = strip_suffix(cache_name)
            handle = _get_hisparse_cache(forward_context, layer_name)
            ''':253-259 句柄绑定：block_table=residency[组号]（state row 索引的驻留页表）'''
            handle.bind_cache(kv_caches[cache_name], block_table=residency[resident_source_index])
            handle.residency = residency

    '''── hot 组绑定（:267-320）─────────────────────────────────'''
    for group_id, group in hot_groups:
        '''热区整层大张量（组内共享同一 backing）'''
        raw_tensor = kv_caches.pop(cache_name)
        for handle in (cache_handle, *readers):
            '''
            :287-295 ★ 传引用不拷贝：runtime.hot_block_table 就是 input_block_tables[hot组]。
            batch 行索引；格子值＝热区块号
            '''
            handle.runtime.bind_hot_cache(
                raw_tensor, block_table=block_tables.input_block_tables[group_id]
            )
        '''
        :299-305 校验 resident 和 hot 同 backing、同 stride（热区是从驻留大张量
        之外单划的 slab，但两层视图几何必须一致）
        '''

    '''── source 组绑定（:324-329）──────────────────────────────'''
    for cache_handle in cache_handles:
        '''
        :326 句柄的 source_block_table ＝ input_block_tables[source组]（batch 行索引，
        格子值＝host 池块号；全局行号＝格子值×128＋页内偏移）
        '''
        cache_handle.source_block_table = block_tables.input_block_tables[source_group_id]
