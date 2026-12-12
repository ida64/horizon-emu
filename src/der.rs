//! Just enough DER (ITU-T X.690) to make and read the X.509 certificates
//! and RSA keys the emulator builds for its virtual hardware: definite
//! lengths, the universal types they use, and signing with RSASSA-PKCS1-v1_5
//! and SHA-256.

use rsa::{
    BigUint, Pkcs1v15Sign, RsaPrivateKey,
    traits::{PrivateKeyParts, PublicKeyParts},
};
use sha2::{Digest, Sha256};

/// The `DigestInfo` of a SHA-256 digest without the digest (RFC 8017,
/// section 9.2, note 1), which PKCS #1 v1.5 signatures carry.
pub const SHA256_DIGEST_INFO: [u8; 19] = [
    0x30, 0x31, 0x30, 0x0D, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05,
    0x00, 0x04, 0x20,
];

// Object identifiers, DER contents.
/// 1.2.840.113549.1.1.11, `sha256WithRSAEncryption`.
pub const SHA256_WITH_RSA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0B];
/// 1.2.840.113549.1.1.1, `rsaEncryption`.
pub const RSA_ENCRYPTION: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01];
/// 2.5.4.3, `commonName`.
pub const COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
/// 2.5.4.6, `countryName`.
pub const COUNTRY: &[u8] = &[0x55, 0x04, 0x06];
/// 2.5.4.10, `organizationName`.
pub const ORGANIZATION: &[u8] = &[0x55, 0x04, 0x0A];
/// 2.5.4.11, `organizationalUnitName`.
pub const ORGANIZATIONAL_UNIT: &[u8] = &[0x55, 0x04, 0x0B];
/// 2.5.29.19, `basicConstraints`.
pub const BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1D, 0x13];
/// 2.5.29.15, `keyUsage`.
pub const KEY_USAGE: &[u8] = &[0x55, 0x1D, 0x0F];
/// 2.5.29.37, `extKeyUsage`.
pub const EXTENDED_KEY_USAGE: &[u8] = &[0x55, 0x1D, 0x25];
/// 1.3.6.1.5.5.7.3.2, `id-kp-clientAuth`.
pub const CLIENT_AUTH: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02];

/// A DER element: `tag`, the definite length of `content`, `content`.
pub fn element(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut encoded = vec![tag];
    let len = content.len();
    if len < 0x80 {
        encoded.push(len as u8);
    } else {
        let digits = len.to_be_bytes();
        let significant = &digits[digits.iter().position(|&byte| byte != 0).unwrap()..];
        encoded.push(0x80 | significant.len() as u8);
        encoded.extend_from_slice(significant);
    }
    encoded.extend_from_slice(content);
    encoded
}

pub fn sequence(parts: &[Vec<u8>]) -> Vec<u8> {
    element(0x30, &parts.concat())
}

/// A non-negative INTEGER from its big-endian bytes.
pub fn integer(bytes: &[u8]) -> Vec<u8> {
    let first = bytes.iter().position(|&byte| byte != 0);
    let mut content = first.map_or(vec![0], |first| bytes[first..].to_vec());
    if content[0] & 0x80 != 0 {
        content.insert(0, 0);
    }
    element(0x02, &content)
}

pub fn oid(encoded: &[u8]) -> Vec<u8> {
    element(0x06, encoded)
}

/// A BIT STRING of whole bytes.
pub fn bits(bytes: &[u8]) -> Vec<u8> {
    element(0x03, &[&[0], bytes].concat())
}

/// An `AlgorithmIdentifier` with NULL parameters.
pub fn algorithm(identifier: &[u8]) -> Vec<u8> {
    sequence(&[oid(identifier), element(0x05, &[])])
}

/// A `Name` of one attribute per relative name, each a UTF8String.
pub fn name(attributes: &[(&[u8], &str)]) -> Vec<u8> {
    let relative_names: Vec<Vec<u8>> = attributes
        .iter()
        .map(|&(kind, value)| {
            element(
                0x31,
                &sequence(&[oid(kind), element(0x0C, value.as_bytes())]),
            )
        })
        .collect();
    sequence(&relative_names)
}

pub fn extension(identifier: &[u8], critical: bool, value: &[u8]) -> Vec<u8> {
    let mut parts = vec![oid(identifier)];
    if critical {
        parts.push(element(0x01, &[0xFF]));
    }
    parts.push(element(0x04, value));
    sequence(&parts)
}

/// The `SubjectPublicKeyInfo` of an RSA public key.
pub fn rsa_public_key_info(modulus: &BigUint, exponent: &BigUint) -> Vec<u8> {
    let public_key = sequence(&[
        integer(&modulus.to_bytes_be()),
        integer(&exponent.to_bytes_be()),
    ]);
    sequence(&[algorithm(RSA_ENCRYPTION), bits(&public_key)])
}

/// A whole certificate: `tbs`, the `TBSCertificate` as encoded, signed by
/// `issuer` with RSASSA-PKCS1-v1_5 and SHA-256.
pub fn signed_certificate(tbs: Vec<u8>, issuer: &RsaPrivateKey) -> Vec<u8> {
    let signature = sign_sha256(issuer, &tbs);
    sequence(&[tbs, algorithm(SHA256_WITH_RSA), bits(&signature)])
}

/// RSASSA-PKCS1-v1_5 with SHA-256.
pub fn sha256_pkcs1v15() -> Pkcs1v15Sign {
    Pkcs1v15Sign {
        hash_len: Some(32),
        prefix: SHA256_DIGEST_INFO.into(),
    }
}

/// The RSASSA-PKCS1-v1_5 SHA-256 signature of `message` by `key`.
pub fn sign_sha256(key: &RsaPrivateKey, message: &[u8]) -> Vec<u8> {
    key.sign(sha256_pkcs1v15(), &Sha256::digest(message))
        .expect("an RSA key of 2048 bits or more signs a SHA-256 digest")
}

/// `value` as `N` big-endian bytes; `None` if it does not fit.
pub fn unsigned<const N: usize>(value: &BigUint) -> Option<[u8; N]> {
    let bytes = value.to_bytes_be();
    let mut padded = [0; N];
    padded
        .len()
        .checked_sub(bytes.len())
        .map(|start| padded[start..].copy_from_slice(&bytes))?;
    Some(padded)
}

/// The modulus of `key`, big-endian, as 256 bytes; keys here are 2048-bit.
pub fn modulus_2048(key: &impl PublicKeyParts) -> [u8; 0x100] {
    unsigned(key.n()).expect("a 2048-bit modulus")
}

/// The private exponent of `key`, big-endian, as 256 bytes.
pub fn private_exponent_2048(key: &RsaPrivateKey) -> [u8; 0x100] {
    unsigned(key.d()).expect("an exponent below a 2048-bit modulus")
}

/// One DER element off the front of `data`: its tag, the whole element,
/// its content, and what follows it.
pub fn read(data: &[u8]) -> Option<(u8, &[u8], &[u8], &[u8])> {
    let (&tag, rest) = data.split_first()?;
    let (&first, rest) = rest.split_first()?;
    let (len, rest) = if first < 0x80 {
        (usize::from(first), rest)
    } else {
        let count = usize::from(first & 0x7F);
        if count > size_of::<usize>() {
            return None;
        }
        let (digits, rest) = rest.split_at_checked(count)?;
        let len = digits
            .iter()
            .fold(0, |len, &digit| len << 8 | usize::from(digit));
        (len, rest)
    };
    let (content, after) = rest.split_at_checked(len)?;
    let whole = &data[..data.len() - after.len()];
    Some((tag, whole, content, after))
}

/// The `SubjectPublicKeyInfo` element of an X.509 certificate (RFC 5280,
/// section 4.1): the seventh field of the `TBSCertificate`, or the sixth
/// when the version, `[0]`, is left out.
pub fn subject_public_key_info(certificate: &[u8]) -> Option<&[u8]> {
    let (_, _, certificate, _) = read(certificate)?;
    let (_, _, mut fields, _) = read(certificate)?;
    let (tag, _, _, rest) = read(fields)?;
    if tag == 0xA0 {
        fields = rest;
    }
    // Serial number, signature algorithm, issuer, validity, subject.
    for _ in 0..5 {
        fields = read(fields)?.3;
    }
    let (tag, info, _, _) = read(fields)?;
    (tag == 0x30).then_some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_take_the_long_form_from_128_bytes() {
        assert_eq!(element(4, &[7; 0x7F])[..2], [4, 0x7F]);
        assert_eq!(element(4, &[7; 0x80])[..3], [4, 0x81, 0x80]);
        assert_eq!(element(4, &[7; 0x123])[..4], [4, 0x82, 0x01, 0x23]);
        assert_eq!(integer(&[0, 0, 0x80]), [2, 2, 0, 0x80]);
        assert_eq!(integer(&[0, 0]), [2, 1, 0]);
    }

    #[test]
    fn read_takes_back_what_element_makes() {
        let encoded = [element(4, &[7; 0x123]), vec![9]].concat();
        let (tag, whole, content, rest) = read(&encoded).unwrap();
        assert_eq!(
            (tag, whole.len(), content, rest),
            (4, 0x127, &[7; 0x123][..], &[9][..])
        );
        assert!(read(&[4, 0x82, 0x01]).is_none());
    }
}
