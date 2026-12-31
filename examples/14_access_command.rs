//! Short command on a custom radio link (keys, access cards, remote controls):
//! what error correction does and what it cannot do.
//!
//! **This is not a secure design.** FEC repairs noise; it accepts a forged
//! command as readily as a real one, sends it in the clear, and with enough
//! errors turns it into a different command. A product needs encryption,
//! authentication, replay protection and relay-attack countermeasures, none of
//! which are in this crate.
//!
//! `cargo run --release --example 14_access_command`

use syndrome::{FecError, GolayCode};

fn main() -> Result<(), FecError> {
    let code = GolayCode::new();
    let unlock = [1u8, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0];
    let mut air = [0u8; 24];
    code.encode(&unlock, &mut air)?;
    let mut out = [0u8; 12];

    let mut noisy = air;
    for bit in [2, 11, 19] {
        noisy[bit] ^= 1;
    }
    assert_eq!(code.decode(&noisy, &mut out)?, 3);
    assert_eq!(out, unlock);
    println!("3 bit errors: corrected");

    noisy[5] ^= 1;
    assert!(code.decode(&noisy, &mut out).is_err());
    println!("4 bit errors: detected, command dropped");

    noisy[7] ^= 1;
    assert_eq!(code.decode(&noisy, &mut out)?, 3);
    assert_ne!(out, unlock);
    println!("5 bit errors: WRONG command accepted, so check a MAC before acting");

    // An attacker needs no secret to build a valid codeword: whoever knows or
    // captures the command can send it again.
    let mut forged = [0u8; 24];
    code.encode(&unlock, &mut forged)?;
    assert_eq!(code.decode(&forged, &mut out)?, 0);
    println!("forged command: accepted, so FEC is not authentication");
    Ok(())
}
