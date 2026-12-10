from django import forms

from .models import Bike, ContactInquiry


class ContactInquiryForm(forms.ModelForm):
    """Form rendered in the Contact section of the single-page showroom."""

    class Meta:
        model = ContactInquiry
        fields = ['name', 'email', 'bike', 'message']
        widgets = {
            'name': forms.TextInput(
                attrs={
                    'placeholder': 'Your full name',
                    'autocomplete': 'name',
                }
            ),
            'email': forms.EmailInput(
                attrs={
                    'placeholder': 'you@example.com',
                    'autocomplete': 'email',
                }
            ),
            'message': forms.Textarea(
                attrs={
                    'rows': 4,
                    'placeholder': 'Share your preferred frame size, riding goals, or a time to visit the showroom…',
                }
            ),
        }
        labels = {
            'name': 'Full Name',
            'email': 'Email Address',
            'bike': 'Model of Interest (Optional)',
            'message': 'Message or Appointment Request',
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['bike'].queryset = Bike.objects.filter(is_available=True)
        self.fields['bike'].empty_label = 'General showroom inquiry'
