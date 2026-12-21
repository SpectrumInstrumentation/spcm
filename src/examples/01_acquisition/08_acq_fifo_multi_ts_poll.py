"""
Spectrum Instrumentation GmbH (c)

08_acq_fifo_multi_ts_poll.py

Demonstrates FIFO multi-recording mode with timestamp polling on analog digitizer cards
(M2p, M4i, M4x, M5i families).

This example shows how to:
- Configure multi-channel acquisition with individual channel triggers
- Use timestamp polling to identify which channel triggered each segment
- Process data in segments with hardware-accurate timestamps

Signal setup for testing:
- Channel 0: Sinusoidal signal, 5-20 kHz, ±0.5 V amplitude
- Channel 1: Sinusoidal signal, different frequency, ±0.5 V amplitude

The timestamp buffer records the trigger source for each segment, allowing
post-processing to correlate data with its triggering channel.

See the README in the parent folder for usage instructions.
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
# - First card of type (used below): Analog Input card
with spcm.Card(card_type=spcm.SPCM_TYPE_AI) as card:

    # Configure card for multi-recording FIFO mode
    # SPC_REC_FIFO_MULTI: Each trigger generates a separate segment in the FIFO buffer
    card.card_mode(spcm.SPC_REC_FIFO_MULTI)
    # Number of acquisition loops (0 = continuous until stopped by the user)
    card.loops(0)
    # Set timeout for card operations (5 seconds)
    card.timeout(5 * units.s)

    # Configure input channels 0 and 1
    channels = spcm.Channels(card, card_enable=spcm.CHANNEL0 | spcm.CHANNEL1)
    # Set input range to ±1 V for both channels
    channels.amp(1 * units.V)
    # Enable 50Ω termination (1 = 50Ω, 0 = high impedance)
    channels.termination(1)

    # Configure trigger engine for multi-channel triggering
    trigger = spcm.Trigger(card, channels=channels)
    # Disable OR mask (don't use ext trigger, instead use channel triggers, see below)
    trigger.or_mask(spcm.SPC_TMASK_NONE)

    # Configure trigger for each channel:
    # - ch_or_mask0: Enable trigger on channels 0 and 1
    # - ch_mode: Positive edge trigger (SPC_TM_POS)
    # - ch_level0: Trigger level at 0.4 V (400 mV threshold)
    trigger.ch_or_mask0(channels.ch_mask())
    for channel in channels:
        trigger.ch_mode(channel, spcm.SPC_TM_POS)
        trigger.ch_level0(channel, 0.4 * units.V)

    # Configure sampling clock - MUST be set AFTER channel configuration
    # SPC_CM_INTPLL: Internal PLL clock mode for stable sampling
    clock = spcm.Clock(card)
    clock.mode(spcm.SPC_CM_INTPLL)
    # Set sampling rate to 20 MHz and get the actual achieved rate
    sample_rate = clock.sample_rate(20 * units.MHz, return_unit=units.MHz)

    # FIFO buffer configuration for multi-recording mode
    # total_samples: Maximum samples to acquire (0 = unlimited/until timeout)
    total_samples = 96 * units.KiS
    # num_samples: Size of each recording segment (48Ki samples per trigger)
    num_samples = 48 * units.KiS
    # notify_samples: Notify host after this many samples are available
    notify_samples = 12 * units.KiS
    # num_timestamps: Size of timestamp buffer (8 Ki entries)
    num_timestamps = spcm.KIBI(8)
    
    # Data transfer buffer configuration
    # Segment the transfer into smaller blocks for efficient processing
    num_samples_in_segment = 4 * units.KiS
    num_segments = num_samples // num_samples_in_segment

    # Allocate buffer for segmented data transfer
    # This creates a multi-segment buffer optimized for FIFO mode
    data_transfer = spcm.Multi(card)
    data_transfer.allocate_buffer(
        segment_samples=num_samples_in_segment, 
        num_segments=num_segments
    )
    
    # Set total samples to acquire (96k) and notification threshold (12k)
    data_transfer.to_transfer_samples(total_samples)
    data_transfer.notify_samples(notify_samples)
    # Configure the number of samples after the trigger (post-trigger samples)
    data_transfer.post_trigger(num_samples_in_segment - 128 * units.S)

    # Configure timestamp capture
    # SPC_TSMODE_STARTRESET: Timestamp resets on card start
    # SPC_TSCNT_INTERNAL: Use internal counter for timestamps
    # SPC_TSFEAT_TRGSRC: Include trigger source information in timestamps
    ts = spcm.TimeStamp(card)
    ts.mode(
        spcm.SPC_TSMODE_STARTRESET, 
        spcm.SPC_TSCNT_INTERNAL, 
        spcm.SPC_TSFEAT_TRGSRC
    )
    # Allocate buffer for timestamp data (8 Ki entries)
    ts.allocate_buffer(num_timestamps)

    # Start timestamp buffer transfer with polling mode
    # M2CMD_EXTRA_POLL: Enable polling for timestamp data
    ts.start_buffer_transfer(spcm.M2CMD_EXTRA_POLL)

    # Start data transfer
    # M2CMD_DATA_STARTDMA: Begin DMA data transfer to host buffer
    data_transfer.start_buffer_transfer(spcm.M2CMD_DATA_STARTDMA)

    # Enable card and start trigger engine
    # M2CMD_CARD_ENABLETRIGGER: Arm the card for triggering
    card.start(spcm.M2CMD_CARD_ENABLETRIGGER)

    segment_cnt = 0
    print("Recording... press Ctrl+C to stop")

    try:
        # Iterate over incoming data blocks from the FIFO buffer
        for data_block in data_transfer:
            # Poll for timestamp data corresponding to the current data block
            # Returns array of timestamps, one per segment in the data block
            ts_data_range = ts.poll(data_block.shape[0])

            # Process each segment in the current data block
            for ts_arr, segment_data in zip(ts_data_range, data_block):
                # Convert timestamp counter value to time in seconds
                # ts_arr[0]: Lower 8 bytes of the timestamp counter
                # Divided by sample_rate to get time in seconds
                timestampVal2 = (ts_arr[0] / sample_rate).to_base_units()

                # Extract trigger source from timestamp data
                # ts_arr[1]: Trigger source mask indicating which channel triggered
                trgsrc_ch0 = (ts_arr[1] & spcm.SPC_TRGSRC_MASK_CH0).any()
                trgsrc_ch1 = (ts_arr[1] & spcm.SPC_TRGSRC_MASK_CH1).any()

                # Convert raw ADC data to voltage using channel calibration
                unit_data_block = channels[0].convert_data(segment_data, units.V)

                # Calculate min/max of the segment for display
                minimum = np.min(unit_data_block)
                maximum = np.max(unit_data_block)
                
                # Print segment info: timestamp, signal range, and trigger source
                print(f"Segment[{segment_cnt}]: Time: {timestampVal2}, Minimum: {minimum}, Maximum: {maximum}, CH0: {trgsrc_ch0}, CH1: {trgsrc_ch1}")
                segment_cnt += 1
    except KeyboardInterrupt:
        print("Recording stopped by user...")

    print("Finished...")

