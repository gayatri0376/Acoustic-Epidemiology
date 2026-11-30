import os
from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from accounts.models import UserProfile, UserRole

DEMO_USERS = [
    {
        'username': 'doctor',
        'email': 'doctor@example.com',
        'role': UserRole.CLINICIAN,
        'organization': 'Shanghai Children\'s Medical Center',
        'department': 'Pediatric Pulmonology',
        'is_staff': False,
        'is_superuser': False,
    },
    {
        'username': 'demo',
        'email': 'demo@example.com',
        'role': UserRole.CLINICIAN,
        'organization': 'Acoustic Epidemiology Research Group',
        'department': 'Clinical Auscultation AI',
        'is_staff': True,
        'is_superuser': False,
    },
    {
        'username': 'patient',
        'email': 'patient@example.com',
        'role': UserRole.UPLOADER,
        'organization': 'Community Health Contributor',
        'department': 'Outpatient Audio Ingestion',
        'is_staff': False,
        'is_superuser': False,
    },
    {
        'username': 'admin',
        'email': 'admin@example.com',
        'role': UserRole.ADMINISTRATOR,
        'organization': 'System Administration',
        'department': 'IT & ML Infrastructure',
        'is_staff': True,
        'is_superuser': True,
    },
]

DEFAULT_PASSWORD = os.getenv('SEED_PASSWORD', 'SecurePassword123!')

class Command(BaseCommand):
    help = 'Seeds standard development and demo users with verified passwords and profiles'

    def handle(self, *args, **options):
        self.stdout.write(self.style.NOTICE('Starting user seeding...'))
        
        for udata in DEMO_USERS:
            user, created = User.objects.get_or_create(
                username=udata['username'],
                defaults={
                    'email': udata['email'],
                    'is_staff': udata['is_staff'],
                    'is_superuser': udata['is_superuser'],
                    'is_active': True,
                }
            )
            user.email = udata['email']
            user.is_staff = udata['is_staff']
            user.is_superuser = udata['is_superuser']
            user.is_active = True
            user.set_password(DEFAULT_PASSWORD)
            user.save()

            # Ensure profile exists
            profile, p_created = UserProfile.objects.get_or_create(
                user=user,
                defaults={
                    'role': udata['role'],
                    'organization': udata['organization'],
                    'department': udata['department'],
                }
            )
            if not p_created:
                profile.role = udata['role']
                profile.organization = udata['organization']
                profile.department = udata['department']
                profile.save()

            status_str = 'Created' if created else 'Updated password & profile for'
            self.stdout.write(
                self.style.SUCCESS(
                    f"✓ {status_str} {user.username} ({user.email}) | Role: {profile.role} | Password: {DEFAULT_PASSWORD}"
                )
            )

        self.stdout.write(self.style.SUCCESS('\nAll demo users are ready for login!'))
