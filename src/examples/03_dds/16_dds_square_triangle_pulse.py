"""
Spectrum Instrumentation GmbH (c) 2024

16_dds_square_triangle_pulse.py

Demonstrates arbitrary waveform generation using DDS (Direct Digital Synthesis) with
multiple static carriers. This example shows how to synthesize different periodic
waveforms (square, triangle, sawtooth, pulse) by summing their Fourier series
harmonics using individual DDS cores.

Each waveform is constructed by configuring up to 20 DDS cores, where each core
generates one harmonic component of the target waveform. The sum of all cores
produces the final waveform at the card output.

How it works:
- For square waves: Sum of odd harmonics with 1/n amplitude coefficients
- For triangle waves: Sum of odd harmonics with 1/n² alternating coefficients
- For sawtooth waves: Sum of all harmonics with 1/n amplitude coefficients
- For pulse waves: Sum of harmonics with sin(nπd)/nπ coefficients (where d = duty cycle)

Example for analog replay cards (AWG) for the M4i and M4x card families
with installed DDS option.

See the README file in the parent folder for usage instructions.
See LICENSE for distribution terms.
"""

import spcm
from spcm import units

import numpy as np


card : spcm.Card

# Open a card using one of these methods (uncomment your choice):
# - Specific device path: with spcm.Card('/dev/spcm0') as card:
# - Remote TCP/IP: with spcm.Card('TCPIP::192.168.1.10::inst0::INSTR') as card:
# - By serial number: with spcm.Card(serial_number=12345) as card:
# - First card of type (used below): Analog Output card (AWG)
with spcm.Card(card_type=spcm.SPCM_TYPE_AO) as card:

    # Set card to standard DDS replay mode
    # SPC_REP_STD_DDS: Standard DDS mode for arbitrary waveform generation
    card.card_mode(spcm.SPC_REP_STD_DDS)

    # Configure all output channels (default: all channels enabled)
    channels = spcm.Channels(card) # enable all channels
    channels.enable(True)
    # Set output load impedance to 50Ω for proper signal termination
    channels.output_load(50 * units.ohm)
    # Set output amplitude range to ±500 mV
    channels.amp(500 * units.mV)
    
    # IMPORTANT: Write the channel configuration to the card
    # This activates the card's system clock signals, which are required for DDS
    # operation. Without this, DDS will not function correctly.
    card.write_setup() 
    
    # Create DDS object for the card with all channels
    dds = spcm.DDS(card, channels=channels)
    # Reset all DDS cores to default state
    # This clears any previous configuration and prepares for new settings
    dds.reset()

    # Set the fundamental frequency (1st harmonic) to 5 MHz
    # This becomes the base frequency for all waveform harmonics
    base_freq = 5 * units.MHz
    dds[0].freq((1) * base_freq)

    # Read back the actual base frequency set on the card
    # (may differ slightly due to clock constraints)
    base_freq = dds[0].get_freq(return_unit=units.MHz)
    print(f"Base frequency set to {base_freq}")

    # Maximum amplitude for all harmonic components (40% of full scale)
    # This ensures the sum of all harmonics stays within the output range
    max_amplitude = 40 * units.percent

    # Arrays to store the configuration for each of the 20 DDS cores
    indices = np.zeros(20)       # Harmonic index (n in Fourier series)
    amplitudes = np.zeros(20)    # Amplitude for each harmonic
    coeff = np.zeros(20)         # Raw Fourier coefficient
    frequencies = np.zeros(20)   # Frequency = n * base_freq
    phases = np.zeros(20)        # Phase for each harmonic

    # Select the waveform type to generate:
    # - 'square': Square wave (50% duty cycle)
    # - 'triangle': Triangle wave
    # - 'saw': Sawtooth wave
    # - 'pulse': Pulse wave with configurable duty cycle
    wave_type = 'square'
    if wave_type == 'square':
        # Square wave: Sum of odd harmonics (n=1,3,5,...)
        # Coefficients: 4/π * 1/n for each odd harmonic
        # Formula: square(t) = (4/π) * Σ[1/(2k+1) * sin((2k+1)ωt)] for k=0..∞
        indices = (2*np.arange(20)+1)          # Odd indices: 1, 3, 5, ..., 39
        coeff = 4/np.pi/indices                # Fourier coefficients for square wave

        amplitudes = max_amplitude * coeff
        frequencies = indices * base_freq      # Harmonic frequencies
        phases = np.zeros(20)                  # All sine components (0° phase = sine)

    elif wave_type == 'triangle':
        # Triangle wave: Sum of odd harmonics with alternating signs
        # Coefficients: 8/π² * 1/n² * (-1)^((n-1)/2) for odd n
        # Formula: triangle(t) = (8/π²) * Σ[(-1)^k/(2k+1)² * sin((2k+1)ωt)] for k=0..∞
        indices = (2*np.arange(20)+1)          # Odd indices: 1, 3, 5, ..., 39
        coeff = 8/np.pi**2/indices**2*(-1)**((indices-1)/2)  # Alternating coefficients

        amplitudes = max_amplitude * coeff
        frequencies = indices * base_freq      # Harmonic frequencies
        phases = np.zeros(20)                  # All sine components

    elif wave_type == 'saw':
        # Sawtooth wave: Sum of all harmonics (n=1,2,3,...)
        # Coefficients: -2/π * 1/n for each harmonic
        # Formula: sawtooth(t) = (-2/π) * Σ[1/n * sin(nωt)] for n=1..∞
        indices = (np.arange(20)+1)            # All indices: 1, 2, 3, ..., 20
        coeff = -1/np.pi/indices               # Fourier coefficients for sawtooth

        amplitudes = max_amplitude * coeff
        frequencies = indices * base_freq      # Harmonic frequencies
        phases = np.zeros(20)                  # All sine components

    elif wave_type == 'pulse':
        # Pulse wave with configurable duty cycle
        # Coefficients: 2 * duty_cycle / (nπ) * sin(nπ * duty_cycle) for DC, cos for AC
        # Formula: pulse(t) = duty_cycle + (2/π) * Σ[sin(nπd)/n * cos(nωt - π/2)]
        duty_cycle = 0.2  # 20% duty cycle

        # The DC component (0th harmonic) - sets the average voltage level
        indices[0] = 0                          # DC index
        coeff[0] = duty_cycle                   # DC coefficient = duty cycle
        phases[0] = 90                          # 90° phase shift for cosine

        # AC components (harmonics 1-19)
        indices[1:] = np.arange(1, 20)          # Indices 1, 2, 3, ..., 19
        # Fourier coefficients for pulse wave AC components
        coeff[1:] = 2/np.pi/indices[1:] * np.sin(np.pi * indices[1:] * duty_cycle)
        phases[1:] = 90 * np.ones(19)          # 90° phase = cosine waves

        amplitudes = max_amplitude * coeff
        frequencies = indices * base_freq      # Harmonic frequencies

    # Configure each of the 20 DDS cores with its harmonic parameters
    # Each core generates one harmonic component of the target waveform
    num_cores = 20
    for core_index in range(num_cores):
        core = dds[core_index]
        # Set amplitude for this harmonic (scaled by max_amplitude)
        core.amp(amplitudes[core_index])
        # Set frequency for this harmonic (n * base_freq)
        core.freq(frequencies[core_index])
        # Set phase for this harmonic (0° for sine, 90° for cosine)
        core.phase(phases[core_index])

    # Configure DDS execution mode:
    # exec_at_trg(): All DDS cores start simultaneously on trigger
    dds.exec_at_trg()

    # Write all DDS configurations to the card hardware
    # This transfers the core settings from software to the card's DDS engine
    dds.write_to_card()

    # Start DDS output with trigger configuration:
    # M2CMD_CARD_ENABLETRIGGER: Enable the card's trigger system
    # M2CMD_CARD_FORCETRIGGER: Force an immediate trigger to start DDS
    # This combination starts DDS output immediately without waiting for external trigger
    card.start(spcm.M2CMD_CARD_ENABLETRIGGER, spcm.M2CMD_CARD_FORCETRIGGER)

    # Wait for user input before exiting
    # The DDS continues generating the waveform after the script ends
    input("Press Enter to Exit")
