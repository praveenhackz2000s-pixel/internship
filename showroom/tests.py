from decimal import Decimal

from django.test import TestCase
from django.urls import reverse

from .models import Bike, ContactInquiry


class ShowroomTests(TestCase):
    def test_seeded_placeholder_bikes_exist_and_render_on_home(self):
        """Initial migration seeds placeholder bikes and renders all home sections."""
        self.assertGreaterEqual(Bike.objects.filter(is_available=True).count(), 6)

        response = self.client.get(reverse('showroom:home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Alder Randonneur 650B')
        self.assertContains(response, 'id="collection"')
        self.assertContains(response, 'id="about"')
        self.assertContains(response, 'id="contact"')

    def test_bike_detail_page_displays_full_specifications(self):
        bike = Bike.objects.first()
        response = self.client.get(bike.get_absolute_url())
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, bike.name)
        self.assertContains(response, bike.frame_type)
        self.assertContains(response, bike.drivetrain)
        self.assertContains(response, bike.weight)

    def test_unavailable_bike_returns_404(self):
        hidden_bike = Bike.objects.create(
            name='Prototype Gravel',
            description='Internal test frame.',
            price=Decimal('2400.00'),
            frame_type='Steel',
            drivetrain='1x11',
            weight='9.8 kg',
            is_available=False,
        )
        response = self.client.get(hidden_bike.get_absolute_url())
        self.assertEqual(response.status_code, 404)

    def test_contact_form_saves_inquiry_and_redirects(self):
        bike = Bike.objects.first()
        response = self.client.post(
            reverse('showroom:home'),
            data={
                'name': 'Clara Vance',
                'email': 'clara@example.com',
                'bike': bike.pk,
                'message': 'Would like to book a 54cm test ride on Saturday.',
            },
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(ContactInquiry.objects.count(), 1)
        inquiry = ContactInquiry.objects.first()
        self.assertEqual(inquiry.name, 'Clara Vance')
        self.assertEqual(inquiry.bike, bike)
        self.assertContains(response, 'Thank you, Clara Vance.')

    def test_contact_form_validation_rejects_empty_submission(self):
        response = self.client.post(
            reverse('showroom:home'),
            data={'name': '', 'email': 'not-an-email', 'message': ''},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(ContactInquiry.objects.count(), 0)
        self.assertContains(response, 'Please review the highlighted fields')

    def test_preselected_bike_query_param_sets_initial_form_choice(self):
        bike = Bike.objects.get(slug='mercer-corsa-road')
        response = self.client.get(f"{reverse('showroom:home')}?bike={bike.slug}")
        self.assertEqual(response.status_code, 200)
        form = response.context['form']
        self.assertEqual(form.initial.get('bike'), bike)
