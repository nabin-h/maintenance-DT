import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.actor_lr = 3e-4
    config.value_lr = 3e-4
    config.critic_lr = 3e-4

    config.hidden_dims = (256, 256)

    config.discount = 0.95
    config.expectile = 0.7
    config.temperature = 3.0
    config.tau = 0.005
    config.dropout_rate = None

    config.opt_decay_schedule = 'cosine' # decay optimizer lr

    return config
