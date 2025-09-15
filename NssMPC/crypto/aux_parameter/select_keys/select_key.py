from NssMPC.crypto.aux_parameter import Parameter


class SelectKey(Parameter):
    def __init__(self):
        self.w = None
        self.z = None

    @staticmethod
    def gen(s_r_in, x_r_in):
        """
        Generates two selection keys based on input values ``s_r_in`` and ``x_r_in``. It uses secret sharing to split these values into two shares for secure computations.

        :param s_r_in: Blinding factor for select bit s
        :type s_r_in: RingTensor
        :param x_r_in: Blinding factor for data x
        :type x_r_in: RingTensor
        :return: shared key pairs k0 and k1
        :rtype: tuple
        """
        w = s_r_in * x_r_in
        z = 2 * s_r_in * x_r_in

        k0, k1 = SelectKey(), SelectKey()
        from NssMPC import ArithmeticSecretSharing
        k0.w, k1.w = ArithmeticSecretSharing.share(w, 2)
        k0.z, k1.z = ArithmeticSecretSharing.share(z, 2)

        k0.w, k1.w, k0.z, k1.z = k0.w.item, k1.w.item, k0.z.item, k1.z.item
        return k0, k1
