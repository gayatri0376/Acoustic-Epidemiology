from django.core.management.base import BaseCommand
from accounts.seeding import seed_demo_users


class Command(BaseCommand):
    help = 'Seeds standard development and demo users with verified passwords and profiles'

    def handle(self, *args, **options):
        self.stdout.write(self.style.NOTICE('Starting user seeding...'))

        for user, profile, created, password in seed_demo_users(reset_passwords=True):
            status_str = 'Created' if created else 'Updated password & profile for'
            self.stdout.write(
                self.style.SUCCESS(
                    f"✓ {status_str} {user.username} ({user.email}) | Role: {profile.role} | Password: {password}"
                )
            )

        self.stdout.write(self.style.SUCCESS('\nAll demo users are ready for login!'))
