"""Shared model download, verification, and non-destructive replacement."""


def install_weights(base, directory, specs, call, model_status, backup_path,
                    extra_download=(), convert=None, cleanup=()):
    for repo, name, weight in specs:
        dest = directory / name
        if not model_status(dest, weight):
            print('复用已有模型：', dest, flush=True)
            continue
        staging = directory / ('.' + name + '.download')
        staging.mkdir(exist_ok=True)
        print('下载或恢复：', repo, flush=True)
        call([base, '-m', 'huggingface_hub.cli.hf', 'download', repo,
              '--local-dir', staging, *extra_download])
        if convert:
            call([base, convert, staging])
        problem = model_status(staging, weight)
        if problem:
            raise RuntimeError('下载或转换后模型检查未通过：' + problem)
        if dest.exists():
            backup_path(dest)
        staging.rename(dest)
        for name in cleanup:
            (dest / name).unlink(missing_ok=True)
        print('模型安装完成：', dest, flush=True)
