import sys
from django.apps import AppConfig
from django.db.models.signals import post_migrate


def _auto_seed_on_empty_db(sender, **kwargs):
    """Automatically create demo users after migrate when no users exist yet."""
    if 'test' in sys.argv:
        return
    try:
        from django.contrib.auth.models import User
        from accounts.seeding import seed_demo_users

        if User.objects.count() == 0:
            seed_demo_users(reset_passwords=False)
    except Exception:
        # Never block migrations if auth tables are not ready yet
        pass


class AccountsConfig(AppConfig):
    name = 'accounts'

    def ready(self):
        post_migrate.connect(_auto_seed_on_empty_db, sender=self)
