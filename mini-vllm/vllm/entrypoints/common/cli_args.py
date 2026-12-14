'''对应真实文件：vllm/entrypoints/common/cli_args.py（:432 起）'''
"""CLI 参数注册：serve 的全部 flags 在这里组装。"""


def make_arg_parser(parser) -> "FlexibleArgumentParser":
    '''真实 docstring 原话：
    "We rely on the helper methods of FrontendArgs and AsyncEngineArgs to
    register all arguments instead of manually enumerating them here."
    （几百个引擎 flag 靠 helper 类批量注册，不在这里手写）
    '''
    '''serve 专属：模型位置参数＋无头模式等少数项（真实 :437-460 手写的部分）'''
    parser.add_argument("model_tag", type=str, nargs="?", help="The model tag to serve")
    parser.add_argument("--headless", action="store_true", default=False)
    '''引擎参数：--max-num-seqs/--block-size/... 全部由 helper 批量注册
    （真实实现：FrontendArgs.add_cli_args(parser) ＋ AsyncEngineArgs 的
    add_cli_args——EngineArgs 每个 dataclass 字段生成一个 flag，
    与 LLM(**kwargs) 离线路径是同一个编译来源）'''
    AsyncEngineArgs.add_cli_args(parser)
    return parser
