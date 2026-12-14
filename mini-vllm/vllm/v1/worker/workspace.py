'''对应真实文件：vllm/v1/worker/workspace.py（:49/:132/:293 起）'''
"""WorkspaceManager：跨阶段复用的常驻资源登记处。

真实调用方（NPU 例）：
· vllm_ascend/hisparse/backend.py::prepare_hisparse_workspaces——
  profile 前给每个 index_group 领一份 resolver scratch（get_persistent_resource）
· NPUWorker.initialize_from_config——kv_cache_allocation_context
  （可丢弃池：sleep/wake 时整池让渡，账本类元数据留在池外）
"""


class WorkspaceManager:
    """真实 :49：按 key 存"常驻资源"——同 key 只造一份，跨阶段复用"""

    def get_persistent_resource(self, key, factory):
        '''真实 :132：key 存在就复用旧份，不存在就 factory() 造一份
        登记下来。key 用"身份"（元组里塞 object()）而不是形状——
        登记表不保留 runtime/池 owner，防生命周期纠缠'''
        ...


def current_workspace_manager() -> WorkspaceManager:
    '''真实 :293：全局单例入口（进程级 _manager）'''
    ...
