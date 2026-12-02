import os

DEMO_USERS = [
    {
        'username': 'doctor',
        'email': 'doctor@example.com',
        'role_name': 'CLINICIAN',
        'organization': "Shanghai Children's Medical Center",
        'department': 'Pediatric Pulmonology',
        'is_staff': False,
        'is_superuser': False,
    },
    {
        'username': 'demo',
        'email': 'demo@example.com',
        'role_name': 'CLINICIAN',
        'organization': 'Acoustic Epidemiology Research Group',
        'department': 'Clinical Auscultation AI',
        'is_staff': True,
        'is_superuser': False,
    },
    {
        'username': 'patient',
        'email': 'patient@example.com',
        'role_name': 'UPLOADER',
        'organization': 'Community Health Contributor',
        'department': 'Outpatient Audio Ingestion',
        'is_staff': False,
        'is_superuser': False,
    },
    {
        'username': 'admin',
        'email': 'admin@example.com',
        'role_name': 'ADMINISTRATOR',
        'organization': 'System Administration',
        'department': 'IT & ML Infrastructure',
        'is_staff': True,
        'is_superuser': True,
    },
]


def get_default_seed_password():
    return os.getenv('SEED_PASSWORD', 'SecurePassword123!')


def seed_demo_users(reset_passwords=True):
    """Create or update standard demo users and profiles. Returns per-user status."""
    from django.contrib.auth.models import User
    from accounts.models import UserProfile

    password = get_default_seed_password()
    results = []

    for udata in DEMO_USERS:
        user, created = User.objects.get_or_create(
            username=udata['username'],
            defaults={
                'email': udata['email'],
                'is_staff': udata['is_staff'],
                'is_superuser': udata['is_superuser'],
                'is_active': True,
            },
        )

        if created or reset_passwords:
            user.email = udata['email']
            user.is_staff = udata['is_staff']
            user.is_superuser = udata['is_superuser']
            user.is_active = True
            user.set_password(password)
            user.save()

        profile, p_created = UserProfile.objects.get_or_create(
            user=user,
            defaults={
                'role': udata['role_name'],
                'organization': udata['organization'],
                'department': udata['department'],
            },
        )
        if not p_created and (created or reset_passwords):
            profile.role = udata['role_name']
            profile.organization = udata['organization']
            profile.department = udata['department']
            profile.save()

        results.append((user, profile, created, password))

    return results
