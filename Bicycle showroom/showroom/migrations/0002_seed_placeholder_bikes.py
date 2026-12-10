"""
Data migration seeding initial PLACEHOLDER bicycles for the showroom MVP.

These sample entries ensure the showroom gallery and detail pages render
immediately after running `python manage.py migrate`. Replace or remove them
anytime via the Django Admin interface (`/admin/`).
"""

from decimal import Decimal
from django.db import migrations


PLACEHOLDER_BIKES = [
    {
        'name': 'Alder Randonneur 650B',
        'slug': 'alder-randonneur-650b',
        'category': 'Randonneur',
        'tagline': 'Sample Entry — Long-distance steel audax machine with classic geometry',
        'description': (
            '[Placeholder Description] Built around double-butted chromoly tubing with '
            'low-trail fork geometry, the Alder Randonneur 650B is tailored for all-day '
            'backroad riding. Supple wide tires, alloy mudguards, and balanced carrying '
            'manners make it equally composed on brisk club centuries or weekend tours.'
        ),
        'price': Decimal('2850.00'),
        'image': 'bikes/alder-randonneur.png',
        'frame_type': 'Reynolds 725 Lugged Chromoly Steel',
        'drivetrain': 'Shimano 105 2x11-speed',
        'weight': '10.6 kg',
        'fork': 'Brazed CrMo low-trail fork, rack & fender eyelets',
        'brakes': 'Paul Neo-Retro / Touring Cantilever',
        'wheelset': '650B Velocity A23 Alloy, 32H',
        'tires': '650B x 42mm Tan-Wall Supple Slick',
        'saddle_and_finishing': 'Brooks B17 Leather Saddle, Quill Stem & Alloy Drops',
        'sizes_available': '50, 52, 54, 56, 58 cm',
        'finish_colour': 'Deep British Racing Green',
        'display_order': 1,
    },
    {
        'name': 'Mercer Corsa Road',
        'slug': 'mercer-corsa-road',
        'category': 'Road',
        'tagline': 'Sample Entry — Responsive steel road bicycle for spirited tarmac miles',
        'description': (
            '[Placeholder Description] Crisp handling meets timeless Italian-inspired '
            'proportions. Crafted with lightweight air-hardened steel tubing and a '
            'traditional horizontal top tube, the Mercer Corsa delivers lively acceleration '
            'without sacrificing compliance on rough country lanes.'
        ),
        'price': Decimal('3290.00'),
        'image': 'bikes/mercer-corsa.png',
        'frame_type': 'Columbus Spirit TIG/Fillet Steel',
        'drivetrain': 'Campagnolo Centaur 2x11-speed',
        'weight': '8.8 kg',
        'fork': 'Straight-blade Carbon / Alloy Steerer',
        'brakes': 'Campagnolo Dual-Pivot Rim Calipers',
        'wheelset': '700c Hand-Laced Silver Box-Section Alloy',
        'tires': '700 x 28mm Cotton Casing Road',
        'saddle_and_finishing': 'Perforated Leather Saddle, Compact Alloy Cockpit',
        'sizes_available': '52, 54, 56, 58, 60 cm',
        'finish_colour': 'Oxblood Burgundy',
        'display_order': 2,
    },
    {
        'name': 'Bridger All-Road Gravel',
        'slug': 'bridger-all-road-gravel',
        'category': 'Gravel',
        'tagline': 'Sample Entry — Capable mixed-surface tourer with generous tire clearance',
        'description': (
            '[Placeholder Description] Engineered for unpaved forest passes and broken '
            'asphalt alike. The Bridger pairs a subtly sloped endurance frame with wide-range '
            'gearing and hydraulic stopping power, maintaining understated, quiet lines.'
        ),
        'price': Decimal('3100.00'),
        'image': 'bikes/bridger-gravel.png',
        'frame_type': 'Reynolds 853 Heat-Treated Steel',
        'drivetrain': 'Shimano GRX 810 1x11-speed',
        'weight': '9.9 kg',
        'fork': 'Full Carbon Gravel Fork, Internal Dynamo Routing',
        'brakes': 'Shimano GRX Hydraulic Disc (160mm)',
        'wheelset': '700c Tubeless-Ready Alloy, Thru-Axle',
        'tires': '700 x 44mm Tan-Wall Gravel',
        'saddle_and_finishing': 'Leather All-Weather Saddle, Flared Drop Bar',
        'sizes_available': '49, 52, 55, 58 cm',
        'finish_colour': 'Midnight Navy',
        'display_order': 3,
    },
    {
        'name': 'Linden City Porteur',
        'slug': 'linden-city-porteur',
        'category': 'City',
        'tagline': 'Sample Entry — Upright step-through town bicycle built for daily errands',
        'description': (
            '[Placeholder Description] Designed for unhurried urban riding in everyday '
            'attire. Featuring a low step-through frame, swept-back handlebars, full-coverage '
            'fenders, and a low-maintenance internal gear hub, the Linden brings effortless '
            'poise to the daily commute.'
        ),
        'price': Decimal('1680.00'),
        'image': 'bikes/linden-porteur.png',
        'frame_type': '4130 Chromoly Step-Through',
        'drivetrain': 'Shimano Alfine 8-speed Internal Hub',
        'weight': '12.4 kg',
        'fork': 'Lugged Steel Crowned Fork',
        'brakes': 'Long-Reach Dual-Pivot Alloy Calipers',
        'wheelset': '700c Double-Wall Silver Alloy',
        'tires': '700 x 38mm Puncture-Belted Touring',
        'saddle_and_finishing': 'Sprung Leather Saddle, Stitched Grips & Porteur Bars',
        'sizes_available': '48, 52, 56 cm',
        'finish_colour': 'Sage & Heritage Green',
        'display_order': 4,
    },
    {
        'name': 'Kestrel Pista Classic',
        'slug': 'kestrel-pista-classic',
        'category': 'Track',
        'tagline': 'Sample Entry — Minimalist fixed-gear & single-speed steel classic',
        'description': (
            '[Placeholder Description] Stripped to the essentials of frame, wheels, and '
            'cadence. With tight horizontal dropouts, classic track drops, and a flip-flop '
            'rear hub, the Kestrel offers pure mechanical directness.'
        ),
        'price': Decimal('1450.00'),
        'image': 'bikes/kestrel-pista.png',
        'frame_type': 'Double-Butted 4130 Steel Track',
        'drivetrain': '48T / 17T Flip-Flop Single-Speed',
        'weight': '8.4 kg',
        'fork': 'Lugged Track Steel Fork',
        'brakes': 'Front Forged Alloy Caliper (Removable)',
        'wheelset': '700c High-Flange Sealed Track Hubs',
        'tires': '700 x 25mm Tan-Wall Clincher',
        'saddle_and_finishing': 'Suede Racing Saddle, Cotton Bar Tape',
        'sizes_available': '51, 53, 55, 57, 59 cm',
        'finish_colour': 'Charcoal Slate',
        'display_order': 5,
    },
    {
        'name': 'Hawthorn Expedition Tourer',
        'slug': 'hawthorn-expedition-tourer',
        'category': 'Touring',
        'tagline': 'Sample Entry — Heavy-duty continental tourer with triple-chainring range',
        'description': (
            '[Placeholder Description] Built for self-supported crossings where reliability '
            'outweighs every gram. Oversized steel stays resist rear-rack sway under load, '
            'while bar-end shifters and mechanical discs remain serviceable anywhere in the world.'
        ),
        'price': Decimal('2640.00'),
        'image': 'bikes/hawthorn-tourer.png',
        'frame_type': 'Heavy-Gauge Chromoly Touring Frame',
        'drivetrain': 'Shimano Deore / Microshift Bar-End 3x10',
        'weight': '12.9 kg',
        'fork': 'Cro-Mo Touring Fork with Mid-Blade Bosses',
        'brakes': 'TRP Spyre Mechanical Disc (160mm)',
        'wheelset': '700c 36-Spoke Heavy Touring Alloy',
        'tires': '700 x 40mm Expedition Touring',
        'saddle_and_finishing': 'Brooks B17 Imperial, Alloy Fenders & Rear Carrier Ready',
        'sizes_available': '50, 53, 56, 59 cm',
        'finish_colour': 'Deep Harbour Navy',
        'display_order': 6,
    },
]


def seed_placeholder_bikes(apps, schema_editor):
    Bike = apps.get_model('showroom', 'Bike')
    for data in PLACEHOLDER_BIKES:
        Bike.objects.get_or_create(slug=data['slug'], defaults=data)


def remove_placeholder_bikes(apps, schema_editor):
    Bike = apps.get_model('showroom', 'Bike')
    slugs = [item['slug'] for item in PLACEHOLDER_BIKES]
    Bike.objects.filter(slug__in=slugs).delete()


class Migration(migrations.Migration):

    dependencies = [
        ('showroom', '0001_initial'),
    ]

    operations = [
        migrations.RunPython(seed_placeholder_bikes, reverse_code=remove_placeholder_bikes),
    ]
