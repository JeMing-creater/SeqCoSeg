"""Architecture selection only; data, objective, padding and scorer stay common."""


def build_model(name):
    if name == 'reference_dynunet':
        from methods.dynunet.model import build
        return build()
    raise ValueError(f'unsupported model {name!r}')
