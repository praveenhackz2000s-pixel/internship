from django.contrib import admin

from .models import Bike, ContactInquiry


@admin.register(Bike)
class BikeAdmin(admin.ModelAdmin):
    list_display = (
        'name',
        'category',
        'frame_type',
        'price',
        'is_available',
        'display_order',
    )
    list_editable = ('is_available', 'display_order')
    list_filter = ('is_available', 'category')
    search_fields = ('name', 'category', 'frame_type', 'drivetrain', 'description')
    prepopulated_fields = {'slug': ('name',)}

    fieldsets = (
        (
            'Showroom Listing',
            {
                'fields': (
                    'name',
                    'slug',
                    'category',
                    'tagline',
                    'price',
                    'image',
                    'description',
                    ('display_order', 'is_available'),
                )
            },
        ),
        (
            'Key Specifications (Shown on Gallery Cards)',
            {
                'fields': ('frame_type', 'drivetrain', 'weight'),
            },
        ),
        (
            'Detailed Specifications (Shown on Detail Page)',
            {
                'fields': (
                    'fork',
                    'brakes',
                    'wheelset',
                    'tires',
                    'saddle_and_finishing',
                    'finish_colour',
                    'sizes_available',
                ),
            },
        ),
    )


@admin.register(ContactInquiry)
class ContactInquiryAdmin(admin.ModelAdmin):
    list_display = ('name', 'email', 'bike', 'created_at', 'is_reviewed')
    list_editable = ('is_reviewed',)
    list_filter = ('is_reviewed', 'created_at')
    search_fields = ('name', 'email', 'message')
    readonly_fields = ('name', 'email', 'bike', 'message', 'created_at')
