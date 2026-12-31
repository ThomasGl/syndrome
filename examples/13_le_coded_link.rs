//! Long-range Bluetooth LE payload (sensors and other low-rate links) for a
//! software-defined radio: CRC, whitening, FEC and the S=8 pattern mapper,
//! then the way back through a channel that inverts some symbols.
//!
//! This is the PDU block only, without preamble, access address or modulation.
//! On an ordinary Bluetooth chip the radio controller does all of this.
//!
//! `cargo run --release --example 13_le_coded_link`

use syndrome::FecError;
use syndrome::bluetooth::{
    le_coded_phy_code, le_crc24, le_whiten, pattern_demap_s8, pattern_map_s8,
};

fn main() -> Result<(), FecError> {
    let (channel, crc_init) = (37, 0x55_5555);
    let pdu: Vec<u8> = (0..80).map(|i| u8::from(i % 3 == 0)).collect();

    let mut block = pdu.clone();
    block.extend(le_crc24(&pdu, crc_init)?);
    le_whiten(channel, &mut block)?;
    let code = le_coded_phy_code()?;
    let coded = code.encode(&block);
    let mut symbols = vec![0u8; coded.len() * 4];
    pattern_map_s8(&coded, &mut symbols)?;

    // Soft values are positive for 0. Every ninth group of four symbols arrives
    // inverted: inverting lone symbols would be undone by the demapper, and the
    // convolutional decoder would have nothing to correct.
    let mut soft: Vec<f32> = symbols
        .iter()
        .map(|&s| if s == 0 { 1.0 } else { -1.0 })
        .collect();
    soft.chunks_mut(4)
        .step_by(9)
        .for_each(|group| group.iter_mut().for_each(|value| *value = -*value));

    let mut coded_llr = vec![0.0f32; coded.len()];
    pattern_demap_s8(&soft, &mut coded_llr)?;
    let wrong = coded
        .iter()
        .zip(&coded_llr)
        .filter(|&(&bit, &llr)| bit != u8::from(llr < 0.0))
        .count();
    assert!(wrong > 0, "the decoder must have something to correct");
    let mut received = code.decode_soft(&coded_llr);
    le_whiten(channel, &mut received)?;
    let (payload, crc) = received.split_at(pdu.len());

    assert_eq!(
        crc,
        le_crc24(payload, crc_init)?,
        "CRC must accept the packet"
    );
    assert_eq!(payload, pdu);
    println!(
        "{wrong} of {} coded bits wrong, packet recovered, CRC ok",
        coded.len()
    );
    Ok(())
}
