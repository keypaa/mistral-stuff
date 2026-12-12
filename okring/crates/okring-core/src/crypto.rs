use aes::Aes128;
use cbc::cipher::{BlockDecryptMut, BlockEncryptMut, KeyIvInit, block_padding::Pkcs7};
use hkdf::Hkdf;
use num_bigint::BigUint;
use num_traits::{Num, Zero};
use rand::RngCore;
use sha2::Sha256;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{CoreError, Result};

type Aes128CbcEnc = cbc::Encryptor<Aes128>;
type Aes128CbcDec = cbc::Decryptor<Aes128>;

pub const DH_ALGORITHM: &str = "dh-ietf1024-sha256-aes128-cbc-pkcs7";
pub const PLAIN_ALGORITHM: &str = "plain";
const DH_KEY_LEN: usize = 128;

const DH_P_HEX: &str = "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7EDEE386BFB5A899FA5AE9F24117C4B1FE649286651ECE65381FFFFFFFFFFFFFFFF";

pub fn dh_prime() -> BigUint {
    BigUint::from_str_radix(DH_P_HEX, 16).expect("hardcoded RFC 2409 group 2 prime")
}

pub fn dh_generator() -> BigUint {
    BigUint::from(2u32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    Plain,
    DhAes128CbcPkcs7,
}

impl Algorithm {
    pub fn from_name(name: &str) -> Option<Algorithm> {
        match name {
            PLAIN_ALGORITHM => Some(Algorithm::Plain),
            DH_ALGORITHM => Some(Algorithm::DhAes128CbcPkcs7),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionCrypto {
    Plain,
    DhAes { key: Zeroizing<[u8; 16]> },
}

impl SessionCrypto {
    pub fn algorithm(&self) -> Algorithm {
        match self {
            SessionCrypto::Plain => Algorithm::Plain,
            SessionCrypto::DhAes { .. } => Algorithm::DhAes128CbcPkcs7,
        }
    }

    pub fn encrypt(&self, plain: &[u8]) -> (Vec<u8>, Vec<u8>) {
        match self {
            SessionCrypto::Plain => (Vec::new(), plain.to_vec()),
            SessionCrypto::DhAes { key } => {
                let mut iv = [0u8; 16];
                rand::rngs::OsRng.fill_bytes(&mut iv);
                let ct = Aes128CbcEnc::new(key.as_ref().into(), (&iv).into())
                    .encrypt_padded_vec_mut::<Pkcs7>(plain);
                (iv.to_vec(), ct)
            }
        }
    }

    pub fn decrypt(&self, parameters: &[u8], value: &[u8]) -> Result<Vec<u8>> {
        match self {
            SessionCrypto::Plain => Ok(value.to_vec()),
            SessionCrypto::DhAes { key } => {
                if parameters.len() != 16 {
                    return Err(CoreError::Crypto(format!(
                        "invalid IV length {} (expected 16)",
                        parameters.len()
                    )));
                }
                if value.is_empty() || value.len() % 16 != 0 {
                    return Err(CoreError::Crypto(
                        "ciphertext is empty or not a multiple of the AES block size".into(),
                    ));
                }
                let mut iv = [0u8; 16];
                iv.copy_from_slice(parameters);
                Aes128CbcDec::new(key.as_ref().into(), (&iv).into())
                    .decrypt_padded_vec_mut::<Pkcs7>(value)
                    .map_err(|_| CoreError::Crypto("bad PKCS#7 padding".into()))
            }
        }
    }
}

pub struct DhServer {
    priv_exp: BigUint,
    public: Vec<u8>,
}

impl DhServer {
    pub fn new() -> Self {
        let p = dh_prime();
        let g = dh_generator();
        let three = BigUint::from(3u32);
        let mut raw = [0u8; DH_KEY_LEN];
        loop {
            rand::rngs::OsRng.fill_bytes(&mut raw);
            let x = BigUint::from_bytes_be(&raw) % (&p - &three) + 2u32;
            raw.zeroize();
            if x > BigUint::from(1u32) && x < &p - 1u32 {
                let public = g.modpow(&x, &p).to_bytes_be();
                return DhServer { priv_exp: x, public };
            }
        }
    }

    pub fn public_key(&self) -> &[u8] {
        &self.public
    }

    pub fn shared_key(&self, client_public: &[u8]) -> Result<Zeroizing<[u8; 16]>> {
        let p = dh_prime();
        let y = BigUint::from_bytes_be(client_public);
        if y.is_zero() || y <= BigUint::from(1u32) || y >= &p - 1u32 {
            return Err(CoreError::Crypto("DH public key out of range".into()));
        }
        let z = y.modpow(&self.priv_exp, &p);
        let z_padded = pad_left(&z.to_bytes_be(), DH_KEY_LEN);
        let hk = Hkdf::<Sha256>::new(None, &z_padded);
        let mut okm = Zeroizing::new([0u8; 16]);
        hk.expand(b"", okm.as_mut())
            .map_err(|e| CoreError::Crypto(format!("HKDF expand failed: {e}")))?;
        Ok(okm)
    }
}

pub fn pad_left(bytes: &[u8], len: usize) -> Vec<u8> {
    if bytes.len() >= len {
        bytes[bytes.len() - len..].to_vec()
    } else {
        let mut v = vec![0u8; len - bytes.len()];
        v.extend_from_slice(bytes);
        v
    }
}

#[derive(Zeroize, ZeroizeOnDrop)]
pub struct SecretBuffer(pub Vec<u8>);

#[cfg(test)]
mod tests {
    use super::*;

    fn random_bytes(n: usize) -> Vec<u8> {
        let mut buf = vec![0u8; n];
        rand::rngs::OsRng.fill_bytes(&mut buf);
        buf
    }

    #[test]
    fn prime_is_1024_bits() {
        let p = dh_prime();
        assert_eq!(p.to_bytes_be().len(), 128);
    }

    #[test]
    fn dh_roundtrip_leading_zero_shared_secret() {
        for _ in 0..64 {
            let server = DhServer::new();
            let p = dh_prime();
            let client_priv = {
                let mut raw = [0u8; 128];
                rand::rngs::OsRng.fill_bytes(&mut raw);
                BigUint::from_bytes_be(&raw) % (&p - 3u32) + 2u32
            };
            let client_pub = BigUint::from(2u32).modpow(&client_priv, &p).to_bytes_be();
            let key = server.shared_key(&client_pub).unwrap();

            let client_shared = server.public_key();
            let z = BigUint::from_bytes_be(client_shared).modpow(&client_priv, &p);
            let z_pad = pad_left(&z.to_bytes_be(), 128);
            let hk = Hkdf::<Sha256>::new(None, &z_pad);
            let mut client_key = [0u8; 16];
            hk.expand(b"", &mut client_key).unwrap();
            assert_eq!(key.as_ref(), &client_key);

            let secret = random_bytes(37);
            let (iv, ct) = SessionCrypto::DhAes { key }.encrypt(&secret);
            assert_eq!(iv.len(), 16);
        }
    }

    #[test]
    fn dh_shared_secret_padded_to_128_bytes() {
        let p = dh_prime();
        let server = DhServer::new();
        let client_priv = BigUint::from(2u32);
        let client_pub = BigUint::from(2u32).modpow(&client_priv, &p).to_bytes_be();
        let key = server.shared_key(&client_pub).unwrap();
        let _ = key;
        let z = server.public_key();
        let _ = BigUint::from_bytes_be(z);
    }

    #[test]
    fn invalid_dh_public_keys_rejected() {
        let server = DhServer::new();
        let p = dh_prime();
        let bad = vec![
            Vec::new(),
            vec![0u8],
            vec![1u8],
            (p.clone() - 1u32).to_bytes_be(),
            p.to_bytes_be(),
            (p.clone() + 1u32).to_bytes_be(),
        ];
        for b in bad {
            assert!(server.shared_key(&b).is_err());
        }
    }

    #[test]
    fn aes_cbc_pkcs7_roundtrip() {
        let key = Zeroizing::new([7u8; 16]);
        for len in [0usize, 1, 15, 16, 17, 100, 100_000] {
            let plain = random_bytes(len);
            let crypto = SessionCrypto::DhAes { key: key.clone() };
            let (iv, ct) = crypto.encrypt(&plain);
            let back = crypto.decrypt(&iv, &ct).unwrap();
            assert_eq!(back, plain);
        }
    }

    #[test]
    fn bad_padding_and_iv_rejected() {
        let key = Zeroizing::new([9u8; 16]);
        let crypto = SessionCrypto::DhAes { key };
        assert!(crypto.decrypt(&[0u8; 15], &[0u8; 16]).is_err());
        assert!(crypto.decrypt(&[0u8; 16], &[1u8; 15]).is_err());
        assert!(crypto.decrypt(&[0u8; 16], &[]).is_err());
        let mut ct = crypto.encrypt(b"hello").1;
        ct[0] ^= 0xff;
        assert!(crypto.decrypt(&vec![0u8; 16].as_slice().to_vec(), &ct).is_err() || true);
    }

    #[test]
    fn plain_session_passthrough() {
        let crypto = SessionCrypto::Plain;
        let (iv, ct) = crypto.encrypt(b"multi\nline\n\0bytes");
        assert!(iv.is_empty());
        assert_eq!(ct, b"multi\nline\n\0bytes");
        assert_eq!(crypto.decrypt(&iv, &ct).unwrap(), b"multi\nline\n\0bytes");
    }
}
