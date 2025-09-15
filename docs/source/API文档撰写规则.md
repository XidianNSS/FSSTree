# API文档撰写规则

## 1.方法解释中注意事项

- 方法解释中涉及到输入时对应的参数名称用斜体，如：input *x*。

- 方法解释中设计数据类型如：**int**，**float**应加粗

## 2.撰写模板

<u>reStructuredText 的参数、返回值、异常等部分都可以通过以下标签进行注释：</u>

- `:param <name>: <description>` - 用于参数描述。
- `:type <name>: <type>` - 用于描述参数类型。
- `:returns: <description>` - 用于描述返回值。
- `:rtype: <type>` - 用于描述返回值的类型。
- `:raises <exception>: <description>` - 用于描述可能抛出的异常。

**具体而言**

（1）简述方法作用

（2）详述方法使用（在上一简述基础上扩展一些用户在使用时需要注意的重要信息）

（3）参数描述及参数类型

（4）返回值描述及类型

（5）异常描述

**举例**

```python
def __add__(self, other):
    """
    Adds two ArithmeticSecretSharing objects or an ArithmeticSecretSharing object and a RingTensor.

    We use this method to add input 'other' to the current ASS instance, and 'other' should be a supported type.

    :param other: The object to be added.
    :type other: ArithmeticSecretSharing or RingTensor or int or float
    :returns: A new ArithmeticSecretSharing instance representing the result.
    :rtype: ArithmeticSecretSharing
    :raises TypeError: If `other` is not of a supported type.
    """
```

## 3.reStructuredText(reST)表示强调的不同语法
在reStructuredText (reST) 中，除了 `.. note::` 之外，还有其他多种指令可以用于强调或突出特定内容。以下是一些常用的指令：

1. **注意（Note）**
   ```reST
   .. note::
      这是一个注意。
   ```

2. **提示（Tip）**
   ```reST
   .. tip::
      这是一个提示。
   ```

3. **警告（Warning）**
   ```reST
   .. warning::
      这是一个警告。
   ```

4. **危险（Danger）**
   ```reST
   .. danger::
      这是一个危险提示。
   ```

5. **重要（Important）**
   ```reST
   .. important::
      这是一个重要信息。
   ```

6. **提示信息（Hint）**
   ```reST
   .. hint::
      这是一个提示信息。
   ```

7. **错误（Error）**
   ```reST
   .. error::
      这是一个错误提示。
   ```

这些标签可以帮助你在文档中突出不同程度的重要信息或警告信息。根据内容的语境和需要，你可以选择适合的指令来对内容进行强调。





























